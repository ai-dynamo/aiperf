// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local-only preparation boundaries shared by native graph inspection tools.

use std::sync::Arc;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::protocol::protocol_dto::TokenizerSpec;
use aiperf_core::tokenizers::TiktokenEncoding;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::input::local_tokenizer::{
    LocalTokenizerError, load_local_tokenizer_unmeasured_with_name_or_path,
};

/// Load a tokenizer from a built-in encoding or already-local tokenizer files.
///
/// This resolver performs no network access. Built-in resolution comes first,
/// matching the oracle's `Tokenizer.from_pretrained`: an exact case-sensitive
/// `builtin` sentinel or `TIKTOKEN_ENCODING_NAMES` member
/// (`tokenizer.py`, also used further down that file) selects the
/// built-in encoding before any filesystem handling, so a same-named local
/// directory or file cannot shadow it. Every other spelling falls through to
/// the local-path branches, where directories resolve `tokenizer.json` first,
/// then native tiktoken model files, then the Hugging Face directory loader.
/// Existing paths that fail to parse remain distinct from unsupported names so
/// callers can surface an actionable local-file error.
pub fn load_local_tokenizer(
    spec: Option<&str>,
) -> Result<Arc<dyn TextTokenizer>, LocalTokenizerError> {
    load_local_tokenizer_with_name_or_path(spec, None)
}

/// Load a lowered spec's run-default binding with native diagnostic timing.
pub fn load_spec_tokenizer(
    spec: &TokenizerSpec,
) -> Result<Arc<dyn TextTokenizer>, LocalTokenizerError> {
    load_local_tokenizer_with_name_or_path(Some(&spec.name), spec.identity.name_or_path.as_deref())
}

/// Load a local tokenizer under its explicit oracle `name_or_path` identity.
///
/// Online Hub directories retain the repository ID used by the oracle for
/// tokenizer-class selection. Built-in encodings and tiktoken directories
/// ignore that identity. The acquisition itself is workload-owned and
/// time-free; this wrapper owns only native diagnostic events.
pub fn load_local_tokenizer_with_name_or_path(
    spec: Option<&str>,
    name_or_path: Option<&str>,
) -> Result<Arc<dyn TextTokenizer>, LocalTokenizerError> {
    use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoaded;
    use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoading;
    aiperf_core::oracle_log!(TokenizerLoading, demoted = true);
    // Demoted diagnostics only: the load duration is reported at debug level,
    // so capture the anchor only when that event can be emitted. Hosted
    // preparation calls the unmeasured entry point and never reaches this read.
    let anchor =
        tracing::enabled!(tracing::Level::DEBUG).then(aiperf_core::clock::RealClockAnchor::now);
    let result = load_local_tokenizer_unmeasured_with_name_or_path(spec, name_or_path);
    if result.is_ok()
        && let Some(anchor) = anchor
    {
        aiperf_core::oracle_log!(
            TokenizerLoaded {
                seconds: anchor.now_ns().max(0) as f64 / 1_000_000_000.0,
            },
            demoted = true
        );
    }
    result
}

/// Begin a built-in encoding's one-time table construction on a second core.
///
/// `TiktokenTokenizer::new` resolves the encoding through `tiktoken-rs`'s
/// process-wide `LazyLock`, so the first construction in a process pays the
/// whole table build — the base64 rank parse, two vocabulary-sized hash maps,
/// the sorted token-byte table and the pre-tokenizer regex — and every later
/// construction is free. On a small corpus that build is most of the dataset
/// load, and all of it sits on the critical path, because preparation cannot
/// begin until the tokenizer exists.
///
/// Starting it as soon as the authored name is known moves the build off that
/// path: it overlaps the rest of process startup, and the load either finds the
/// table already published or waits on the same `LazyLock`. Nothing about the
/// result changes — same encoding, same table, same token ids.
///
/// Returns `None`, and warms nothing, when the authored name is not an exact
/// built-in encoding (there is nothing to warm without guessing, and a guess
/// that misses would burn a core for no gain) or when the process has fewer
/// than [`PREWARM_MIN_CORES`] usable cores (a second thread could only compete
/// with the work it is meant to overlap).
///
/// The returned handle is the caller's to join. Dropping it detaches the
/// thread, which is safe — the thread only publishes a `LazyLock` and exits —
/// but joining keeps a run that ends early from leaving it behind.
pub fn prewarm_builtin_tokenizer(spec: Option<&str>) -> Option<std::thread::JoinHandle<()>> {
    let encoding = spec?.parse::<TiktokenEncoding>().ok()?;
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    if cores < PREWARM_MIN_CORES {
        return None;
    }
    Some(std::thread::spawn(move || {
        // The construction is the whole point; its result is the shared
        // `LazyLock` the load path reads, so there is nothing to return.
        let _ = TiktokenTokenizer::new(encoding);
    }))
}

/// Cores below which [`prewarm_builtin_tokenizer`] declines to spawn.
///
/// Two cores is not enough: the load path runs on one of them, so a warm thread
/// on the other would still contend for memory bandwidth with the very work it
/// is meant to hide behind.
const PREWARM_MIN_CORES: usize = 4;

#[cfg(test)]
mod tests {
    use super::{LocalTokenizerError, load_local_tokenizer, prewarm_builtin_tokenizer};

    #[test]
    fn unmeasured_tokenizer_preserves_resolution_without_debug_timing() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::unmeasured_tokenizer_preserves_resolution_without_debug_timing"
            ),
            &[],
        ) {
            return;
        }
        let writer = aiperf_test_support::tracing_capture::CaptureWriter::default();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .without_time()
            .with_ansi(false)
            .with_writer(writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            assert!(tracing::enabled!(tracing::Level::DEBUG));
            let unmeasured =
                aiperf_workloads::input::local_tokenizer::load_local_tokenizer_unmeasured(Some(
                    "cl100k_base",
                ))
                .unwrap();
            assert!(!writer.contents().contains("Tokenizer(s) configured in"));
            let native = load_local_tokenizer(Some("cl100k_base")).unwrap();
            assert!(writer.contents().contains("Tokenizer(s) configured in"));
            assert_eq!(unmeasured.name(), native.name());
            assert_eq!(
                unmeasured.encode("hello world").unwrap(),
                native.encode("hello world").unwrap()
            );
            assert_eq!(
                aiperf_workloads::input::local_tokenizer::load_local_tokenizer_unmeasured(Some(
                    "unsupported-remote-name"
                ))
                .err()
                .expect("unsupported tokenizer name")
                .to_string(),
                load_local_tokenizer(Some("unsupported-remote-name"))
                    .err()
                    .expect("unsupported tokenizer name")
                    .to_string(),
            );
            println!(
                "DEBUG enabled: hosted tokenizer emits no duration; native tokenizer retains duration; token IDs and errors agree"
            );
        });
    }

    /// The prewarm is a scheduling change only: it must decline every name it
    /// cannot resolve to an exact built-in encoding, and when it does spawn,
    /// the tokenizer the load path then builds must be the same one, with the
    /// same ids.
    #[test]
    fn prewarm_builtin_tokenizer_spawns_only_for_a_builtin_name() {
        assert!(prewarm_builtin_tokenizer(None).is_none());
        assert!(prewarm_builtin_tokenizer(Some("some-org/some-model")).is_none());
        assert!(prewarm_builtin_tokenizer(Some("/tmp/not-a-tokenizer")).is_none());

        let cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let handle = prewarm_builtin_tokenizer(Some("cl100k_base"));
        if cores < 4 {
            assert!(handle.is_none(), "a single-core host must not spawn");
            return;
        }
        handle
            .expect("a built-in name spawns on a multi-core host")
            .join()
            .expect("the prewarm thread only publishes a LazyLock");

        let warmed = load_local_tokenizer(Some("cl100k_base")).unwrap();
        assert_eq!(warmed.name(), "cl100k_base");
        assert_eq!(
            warmed.encode("hello world").unwrap(),
            load_local_tokenizer(Some("cl100k_base"))
                .unwrap()
                .encode("hello world")
                .unwrap()
        );
    }

    #[test]
    fn local_tokenizer_none_and_builtin_select_the_builtin_encoding() {
        let none = load_local_tokenizer(None).unwrap();
        let builtin = load_local_tokenizer(Some("builtin")).unwrap();
        assert_eq!(
            none.count("hello").unwrap(),
            builtin.count("hello").unwrap()
        );
    }

    #[test]
    fn local_tokenizer_recognizes_builtin_encoding() {
        let tokenizer = load_local_tokenizer(Some("cl100k_base")).unwrap();
        assert_eq!(tokenizer.name(), "cl100k_base");
    }

    #[test]
    fn local_tokenizer_builtin_name_wins_over_same_named_cwd_directory() {
        // The oracle resolves `builtin`/`TIKTOKEN_ENCODING_NAMES` before any
        // filesystem handling, so a CWD directory named `cl100k_base` must not
        // shadow the built-in. `set_current_dir` is process-global, so run in a
        // fresh process.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::local_tokenizer_builtin_name_wins_over_same_named_cwd_directory"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("cl100k_base")).unwrap();
        std::fs::create_dir(dir.path().join("builtin")).unwrap();
        let previous = std::env::current_dir().unwrap();
        std::env::set_current_dir(dir.path()).unwrap();
        let resolved = std::panic::catch_unwind(|| {
            let cl = load_local_tokenizer(Some("cl100k_base")).unwrap();
            let builtin = load_local_tokenizer(Some("builtin")).unwrap();
            (cl.name().to_owned(), builtin.name().to_owned())
        });
        std::env::set_current_dir(previous).unwrap();
        let (cl, builtin) = resolved.unwrap();
        assert_eq!(cl, "cl100k_base");
        assert_eq!(builtin, "o200k_base");
    }

    #[test]
    fn local_tokenizer_still_resolves_a_legitimate_relative_directory() {
        // A name that is not a built-in encoding must still resolve a real
        // relative directory, so the precedence fix does not disable local
        // tokenizer paths. `set_current_dir` is process-global.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::local_tokenizer_still_resolves_a_legitimate_relative_directory"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("my-local-tokenizer");
        std::fs::create_dir(&model_dir).unwrap();
        use base64::Engine as _;
        let engine = base64::engine::general_purpose::STANDARD;
        let mut model = String::new();
        for byte in 0u8..=255 {
            model.push_str(&format!("{} {byte}\n", engine.encode([byte])));
        }
        std::fs::write(model_dir.join("tiktoken.model"), model).unwrap();
        let previous = std::env::current_dir().unwrap();
        std::env::set_current_dir(dir.path()).unwrap();
        let resolved = std::panic::catch_unwind(|| {
            load_local_tokenizer(Some("my-local-tokenizer"))
                .unwrap()
                .name()
                .to_owned()
        });
        std::env::set_current_dir(previous).unwrap();
        assert_eq!(resolved.unwrap(), "my-local-tokenizer");
    }

    #[test]
    fn local_tokenizer_routes_other_spellings_like_the_oracle() {
        // The oracle's `Tokenizer.from_pretrained` routes to tiktoken only on
        // exact case-sensitive membership in `TIKTOKEN_ENCODING_NAMES`
        // (tokenizer.py, also used further down that file); every other
        // spelling becomes a Hugging Face name. Resolving one of these locally
        // would silently change the tokenizer and therefore the token counts.
        for spec in [
            "CL100K-BASE",
            "CL100K_BASE",
            "Cl100k_Base",
            "cl100k-base",
            "BUILTIN",
            "Builtin",
            "O200K_BASE",
        ] {
            let error = match load_local_tokenizer(Some(spec)) {
                Err(error) => error,
                Ok(tokenizer) => panic!(
                    "{spec} must not resolve to a built-in encoding, got {:?}",
                    tokenizer.name()
                ),
            };
            assert!(
                matches!(error, LocalTokenizerError::Unsupported { .. }),
                "{spec} must be classified as a non-local name, got {error:?}"
            );
        }
    }

    #[test]
    fn local_tokenizer_classifies_existing_malformed_file_as_load_error() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "not a tokenizer").unwrap();

        let error = match load_local_tokenizer(Some(file.path().to_str().unwrap())) {
            Err(error) => error,
            Ok(_) => panic!("malformed tokenizer file must fail to load"),
        };
        assert!(matches!(error, LocalTokenizerError::Load { .. }));
    }

    #[test]
    fn local_tokenizer_classifies_absent_network_name_as_unsupported() {
        let error = match load_local_tokenizer(Some("acme/missing-tokenizer")) {
            Err(error) => error,
            Ok(_) => panic!("absent tokenizer name must not trigger network loading"),
        };
        assert!(matches!(error, LocalTokenizerError::Unsupported { .. }));
    }

    #[test]
    fn local_tokenizer_loads_tiktoken_model_dir_natively() {
        use base64::Engine as _;

        let dir = tempfile::tempdir().unwrap();
        let engine = base64::engine::general_purpose::STANDARD;
        let mut model = String::new();
        for byte in 0u8..=255 {
            model.push_str(&format!("{} {byte}\n", engine.encode([byte])));
        }
        std::fs::write(dir.path().join("tiktoken.model"), model).unwrap();

        let tokenizer = load_local_tokenizer(Some(dir.path().to_str().unwrap())).unwrap();
        let text = "hello world";
        assert_eq!(
            tokenizer.decode(&tokenizer.encode(text).unwrap()).unwrap(),
            text
        );
        assert_eq!(tokenizer.count("hi").unwrap(), 2);
    }

    #[test]
    fn local_tokenizer_rejects_a_path_that_is_not_a_directory() {
        // The oracle accepts a local tokenizer source only as a directory,
        // so a bare tokenizer file is refused rather than loaded.
        let directory = tempfile::tempdir().expect("temp dir");
        let file = directory.path().join("tokenizer.json");
        std::fs::write(&file, "{}").expect("write tokenizer file");
        let error = match load_local_tokenizer(Some(file.to_str().unwrap())) {
            Err(error) => error,
            Ok(tokenizer) => panic!("a tokenizer file must not load, got {:?}", tokenizer.name()),
        };
        assert!(format!("{error}").contains("is not a directory"), "{error}");
    }
}
