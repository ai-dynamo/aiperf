// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Injected adapter controls, not actual Docker/DinD export/import qualification.

use super::*;

fn image_id() -> String {
    format!("sha256:{}", "a".repeat(64))
}

#[test]
fn save_streams_binary_bytes_and_hashes_actual_short_writes() {
    #[derive(Default)]
    struct ShortSink(Vec<u8>);
    impl Write for ShortSink {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            let count = bytes.len().min(3);
            self.0.extend_from_slice(&bytes[..count]);
            Ok(count)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let bytes: Vec<u8> = (0..200_017).map(|index| (index % 251) as u8).collect();
    let mut output = ShortSink::default();
    let identity = save_with(&image_id(), &mut output, |arguments, output| {
        assert_eq!(arguments, ["image", "save", "--", image_id().as_str()]);
        output.write_all(&bytes).unwrap();
        Ok(())
    })
    .unwrap();
    assert_eq!(output.0, bytes);
    assert_eq!(identity.length, bytes.len() as u64);
    assert_eq!(identity.sha256, <[u8; 32]>::from(Sha256::digest(&bytes)));
}

#[test]
fn save_refuses_nonopaque_selectors_before_any_provider_effect() {
    for selector in [
        "private-registry/image:private-tag",
        "--platform=linux/amd64",
        "sha256:bad",
    ] {
        let mut called = false;
        let result = save_with(selector, &mut io::sink(), |_, _| {
            called = true;
            Ok(())
        });
        assert!(!called);
        let error = result.unwrap_err();
        assert!(!error.to_string().contains(selector));
    }
}

#[test]
fn failed_or_empty_save_does_not_publish_a_byte_identity() {
    let mut bytes = Vec::new();
    let result = save_with(&image_id(), &mut bytes, |_, output| {
        output.write_all(b"private incomplete archive").unwrap();
        Err(EvalExecutionError::Cancelled)
    });
    assert!(matches!(result, Err(EvalExecutionError::Cancelled)));
    let empty = save_with(&image_id(), &mut io::sink(), |_, _| Ok(()));
    assert!(empty.is_err());
}

#[test]
fn load_consumes_held_stdin_without_a_dash_filename_or_path_lookup() {
    let mut input = tempfile::tempfile().unwrap();
    let expected = b"binary image DATA\0\xff";
    input.write_all(expected).unwrap();
    input.rewind().unwrap();
    load_with(input, |arguments, mut input| {
        assert_eq!(arguments, ["image", "load"]);
        let mut actual = Vec::new();
        input.read_to_end(&mut actual).unwrap();
        assert_eq!(actual, expected);
        Ok(())
    })
    .unwrap();
}

#[test]
fn empty_or_advanced_import_input_refuses_before_any_provider_effect() {
    let empty = tempfile::tempfile().unwrap();
    let mut advanced = tempfile::tempfile().unwrap();
    advanced.write_all(b"archive DATA").unwrap();
    for input in [empty, advanced] {
        let mut called = false;
        let result = load_with(input, |_, _| {
            called = true;
            Ok(())
        });
        assert!(result.is_err());
        assert!(!called);
    }
}

#[test]
fn daemon_api_observation_preserves_old_versions_without_platform_inference() {
    assert_eq!(parse_api_version(b"\"1.47\"\n").unwrap(), "1.47");
    assert_eq!(parse_api_version(b"\"1.48\"\n").unwrap(), "1.48");
    for invalid in [
        b"null".as_slice(),
        b"{}",
        b"\"private-value\"",
        b"\"1.48.extra\"",
        b"1.48",
    ] {
        assert!(parse_api_version(invalid).is_err());
    }
}
