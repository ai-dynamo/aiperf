// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native negative-path evidence for the synthetic audio generator's encoder
//! dependency: with no `ffmpeg` resolvable on `PATH`, MP3
//! generation fails as a `DatasetError` at generation time — the native half
//! of the encoder-availability comparison (the Python AIPerf half is the lazy
//! soundfile import's `ConfigurationError`).

use aiperf_core::rng::{RngRoot, SamplingDistribution};
use aiperf_workloads::dataset::synthesis::generator::{
    NativeAudioGenerator, SyntheticAudioConfig, SyntheticAudioFormat, SyntheticMediaGenerator,
};

#[test]
fn mp3_generation_without_ffmpeg_fails_as_dataset_error() {
    // `PATH` lookup happens at spawn time inside the child, so clearing it
    // here cannot break the child's own re-exec (an absolute current_exe).
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::mp3_generation_without_ffmpeg_fails_as_dataset_error"
        ),
        &[("PATH", Some(""))],
    ) {
        return;
    }
    let config = SyntheticAudioConfig {
        batch_size: 1,
        duration_seconds: SamplingDistribution::fixed(0.02).unwrap(),
        sample_rates_hz: vec![44_100],
        bit_depths: vec![16],
        channels: 1,
        format: SyntheticAudioFormat::Mp3,
    };
    let mut generator = NativeAudioGenerator::new(config, RngRoot::new(Some(42))).unwrap();
    let Err(error) = generator.generate() else {
        panic!("MP3 generation must fail when ffmpeg cannot be launched");
    };
    // `DatasetError::Io` renders only the class label on purpose
    // (`io_conversion_renders_the_message_once`): the `std::io::Error`
    // carrying "failed to launch ffmpeg" stays reachable through
    // `Error::source()` instead of being printed twice. Follow the cause rather
    // than the `Display` string.
    let cause = std::error::Error::source(&error).expect("the io::Error must remain the cause");
    assert!(
        cause.to_string().contains("failed to launch ffmpeg"),
        "unexpected generation error: {error} (cause: {cause})"
    );
}
