// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generated media containers shared by loader, transport, and raw-wire tests.

use std::io::Cursor;

use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};

/// Pillow 13.0.0 source and output fixtures captured by executing
/// `dataset/utils.py::encode_image` at ai-dynamo/aiperf e978c608e0.
/// The RGB input is the 8x8 `(x * 31, y * 29, x * 17 + y * 13)` gradient;
/// PNG sources use level 0 and JPEG sources use quality 75 before the
/// oracle re-encodes them at its production settings.
pub const PIL_ORACLE_PNG_SOURCE_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR4AQHIADf/AQAAAB8AER8AER8AER8AER8AER8AER8AEQQAHQ0AAA0AAA0AAA0AAA0AAA0AAA0AAA0EAB0NAAANAAANAAANAAANAAANAAANAAANBAAdDQAADQAADQAADQAADQAADQAADQAADQQAHQ0AAA0AAA0AAA0AAA0AAA0AAA0AAA0EAB0NAAANAAANAAANAAANAAANAAANAAANBAAdDQAADQAADQAADQAADQAADQAADQAADQQAHQ0AAA0AAA0AAA0AAA0AAA0AAA0AAA1E0gURn7478AAAAABJRU5ErkJggg==";
/// Pillow's level-6 PNG output for [`PIL_ORACLE_PNG_SOURCE_BASE64`].
pub const PIL_ORACLE_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAG0lEQVR4nGNkYGCQZxDERCwMsrwMDFjQ4JQAAETSBRFsoBsSAAAAAElFTkSuQmCC";
/// Pillow's quality-75 JPEG source for the native re-encoding comparison.
pub const PIL_ORACLE_JPEG_SOURCE_BASE64: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAIAAgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDH8O+B/ufuv0ooop0asuU3yXNcV9Vj7x//2Q==";
/// Pillow's quality-85, 4:4:4 JPEG output for [`PIL_ORACLE_JPEG_SOURCE_BASE64`].
pub const PIL_ORACLE_JPEG_BASE64: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAUDBAQEAwUEBAQFBQUGBwwIBwcHBw8LCwkMEQ8SEhEPERETFhwXExQaFRERGCEYGh0dHx8fExciJCIeJBweHx7/2wBDAQUFBQcGBw4ICA4eFBEUHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh7/wAARCAAIAAgDAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDmfh38K/8AVf6N/wCO0YbEamnB/Frsf//Z";

/// Pillow RGBA PNG source with alpha values 64 and 128.
pub const PIL_ORACLE_RGBA_PNG_SOURCE_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAFElEQVR4AQEJAPb/AQoUHkAoKChABIoBNuNYrHYAAAAASUVORK5CYII=";
/// Pillow's level-6 RGBA PNG output, preserving color type and alpha.
pub const PIL_ORACLE_RGBA_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGPkEpFz0NDQcAAABIoBNvtKs1gAAAAASUVORK5CYII=";
/// Pillow I;16 PNG source with samples 0, 255, 256, 40000, and 65535.
pub const PIL_ORACLE_GRAY16_PNG_SOURCE_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAUAAAABEAAAAABjBedsAAAAFklEQVR4AQELAPT/AAAAAP8BAJxA//8NNwPblv70MwAAAABJRU5ErkJggg==";
/// Pillow's level-6 I;16 PNG output, preserving 16-bit grayscale samples.
pub const PIL_ORACLE_GRAY16_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAUAAAABEAAAAABjBedsAAAAE0lEQVR4nGNgYGD4z8gwx+H/fwANNwPbs+xxPAAAAABJRU5ErkJggg==";

/// Pillow 13-generated 4x4 GIF source (base64): a codec enabled only for
/// Hugging Face cells and synthetic sources, never local/downloaded files.
pub const PIL_SOURCE_GIF_BASE64: &str =
    "R0lGODdhBAAEAIEAAAcICQAAAAAAAAAAACwAAAAABAAEAAAICQABCBxIsCCAgAA7";

/// Pillow 13-generated 4x4 BMP source (base64); see [`PIL_SOURCE_GIF_BASE64`].
pub const PIL_SOURCE_BMP_BASE64: &str = "Qk1mAAAAAAAAADYAAAAoAAAABAAAAAQAAAABABgAAAAAADAAAADEDgAAxA4AAAAAAAAAAAAACQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgHCQgH";

/// Pillow 13-generated 4x4 lossless WebP source (base64); see
/// [`PIL_SOURCE_GIF_BASE64`].
pub const PIL_SOURCE_LOSSLESS_WEBP_BASE64: &str =
    "UklGRh4AAABXRUJQVlA4TBEAAAAvA8AAAAdQhB40of+BiOh/AAA=";

/// Build a two-frame multi-picture JPEG with a red 64x48 primary image and a
/// blue 32x24 secondary image.
///
/// The APP2 segment carries little-endian MPF version, frame-count, and entry
/// metadata, not merely an `MPF` signature. The primary entry's size includes
/// the inserted APP2 segment and the secondary entry's offset is relative to
/// the TIFF header, as required by CIPA DC-007.
pub fn two_frame_mpo() -> Vec<u8> {
    let primary = solid_jpeg(64, 48, [255, 0, 0]);
    let secondary = solid_jpeg(32, 24, [0, 0, 255]);
    let app2 = mpf_app2(primary.len(), secondary.len());
    let mut mpo = Vec::with_capacity(primary.len() + app2.len() + secondary.len());
    mpo.extend_from_slice(&primary[..2]);
    mpo.extend_from_slice(&app2);
    mpo.extend_from_slice(&primary[2..]);
    mpo.extend_from_slice(&secondary);
    mpo
}

/// Assert that bytes from [`two_frame_mpo`] were normalized to one metadata-
/// valid JPEG containing the red primary image at its original dimensions.
pub fn assert_single_frame_primary_jpeg(bytes: &[u8]) {
    assert!(bytes.starts_with(&[0xFF, 0xD8, 0xFF]), "missing JPEG SOI");
    assert!(bytes.ends_with(&[0xFF, 0xD9]), "missing final JPEG EOI");
    assert_eq!(
        bytes
            .windows(2)
            .filter(|marker| *marker == [0xFF, 0xD8])
            .count(),
        1,
        "payload must not retain a secondary JPEG"
    );
    assert!(
        !bytes.windows(4).any(|signature| signature == b"MPF\0"),
        "single-frame output must not retain MPF metadata"
    );
    let primary = image::load_from_memory_with_format(bytes, ImageFormat::Jpeg)
        .expect("decode normalized primary JPEG")
        .to_rgb8();
    assert_eq!((primary.width(), primary.height()), (64, 48));
    for pixel in primary.pixels() {
        assert!(
            pixel[0] > 240 && pixel[1] < 16 && pixel[2] < 16,
            "primary pixel must remain red, got {pixel:?}"
        );
    }
}

/// Assert the JPEG quantization tables and 4:4:4 component sampling emitted by
/// Pillow for `quality=85, subsampling=0`.
pub fn assert_pil_jpeg_settings(bytes: &[u8]) {
    const LUMA_QTABLE: [u8; 64] = [
        5, 3, 4, 4, 4, 3, 5, 4, 4, 4, 5, 5, 5, 6, 7, 12, 8, 7, 7, 7, 7, 15, 11, 11, 9, 12, 17, 15,
        18, 18, 17, 15, 17, 17, 19, 22, 28, 23, 19, 20, 26, 21, 17, 17, 24, 33, 24, 26, 29, 29, 31,
        31, 31, 19, 23, 34, 36, 34, 30, 36, 28, 30, 31, 30,
    ];
    const CHROMA_QTABLE: [u8; 64] = [
        5, 5, 5, 7, 6, 7, 14, 8, 8, 14, 30, 20, 17, 20, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
        30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
        30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30,
    ];

    assert!(bytes.starts_with(&[0xFF, 0xD8]), "missing JPEG SOI");
    let mut offset = 2;
    let mut quantization_tables = 0;
    let mut has_444_frame = false;
    while offset < bytes.len() {
        assert_eq!(bytes[offset], 0xFF, "expected JPEG marker at {offset}");
        while bytes.get(offset) == Some(&0xFF) {
            offset += 1;
        }
        let marker = *bytes.get(offset).expect("truncated JPEG marker");
        offset += 1;
        if matches!(marker, 0xDA | 0xD9) {
            break;
        }
        if matches!(marker, 0x01 | 0xD0..=0xD8) {
            continue;
        }
        let length = usize::from(u16::from_be_bytes([
            *bytes.get(offset).expect("truncated JPEG segment"),
            *bytes.get(offset + 1).expect("truncated JPEG segment"),
        ]));
        assert!(length >= 2, "invalid JPEG segment length");
        let payload = bytes
            .get(offset + 2..offset + length)
            .expect("truncated JPEG segment payload");
        match marker {
            0xDB => {
                let expected = match payload.first() {
                    Some(0) => &LUMA_QTABLE,
                    Some(1) => &CHROMA_QTABLE,
                    other => panic!("unexpected JPEG quantization table selector: {other:?}"),
                };
                assert_eq!(payload.get(1..65), Some(expected.as_slice()));
                quantization_tables += 1;
            }
            0xC0 => {
                assert_eq!(payload.first(), Some(&8), "expected baseline 8-bit JPEG");
                assert_eq!(
                    payload.get(5),
                    Some(&3),
                    "Pillow converts JPEG input to RGB"
                );
                for component in 0..3 {
                    let sampling = payload.get(7 + component * 3);
                    assert_eq!(sampling, Some(&0x11), "expected 4:4:4 sampling");
                }
                has_444_frame = true;
            }
            _ => {}
        }
        offset += length;
    }
    assert_eq!(quantization_tables, 2, "missing quality-85 JPEG tables");
    assert!(has_444_frame, "missing baseline 4:4:4 JPEG frame");
}

/// Assert the zlib header Pillow emits for PNG `compress_level=6`.
pub fn assert_pil_png_compression(bytes: &[u8]) {
    let idat = bytes
        .windows(4)
        .position(|chunk| chunk == b"IDAT")
        .map(|position| &bytes[position + 4..])
        .expect("missing PNG IDAT chunk");
    assert_eq!(
        idat.get(..2),
        Some(&[0x78, 0x9C][..]),
        "expected zlib level 6"
    );
}

fn solid_jpeg(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let image = ImageBuffer::<Rgb<u8>, _>::from_pixel(width, height, Rgb(color));
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut encoded, ImageFormat::Jpeg)
        .expect("encode test JPEG");
    encoded.into_inner()
}

fn mpf_app2(primary_jpeg_len: usize, secondary_len: usize) -> Vec<u8> {
    // SOI + APP2 marker + segment length + `MPF\0` puts the TIFF header at 10.
    const TIFF_OFFSET: usize = 10;
    const IFD_ENTRIES: usize = 3;
    const MP_ENTRY_LEN: usize = 16;
    const TIFF_LEN: usize = 8 + 2 + IFD_ENTRIES * 12 + 4 + 2 * MP_ENTRY_LEN;
    const MP_ENTRIES_OFFSET: u32 = (8 + 2 + IFD_ENTRIES * 12 + 4) as u32;

    let primary_len = primary_jpeg_len + (TIFF_OFFSET - 2) + TIFF_LEN;
    let secondary_offset = primary_len - TIFF_OFFSET;
    let mut tiff = Vec::with_capacity(TIFF_LEN);
    tiff.extend_from_slice(b"II");
    push_u16(&mut tiff, 42);
    push_u32(&mut tiff, 8);
    push_u16(&mut tiff, IFD_ENTRIES as u16);

    // MPF version, number of frames, and the two 16-byte MP entries.
    push_u16(&mut tiff, 0xB000);
    push_u16(&mut tiff, 7);
    push_u32(&mut tiff, 4);
    tiff.extend_from_slice(b"0100");
    push_u16(&mut tiff, 0xB001);
    push_u16(&mut tiff, 4);
    push_u32(&mut tiff, 1);
    push_u32(&mut tiff, 2);
    push_u16(&mut tiff, 0xB002);
    push_u16(&mut tiff, 7);
    push_u32(&mut tiff, (2 * MP_ENTRY_LEN) as u32);
    push_u32(&mut tiff, MP_ENTRIES_OFFSET);
    push_u32(&mut tiff, 0);

    for (attributes, size, offset) in [
        (0x0003_0000, primary_len, 0),
        (0, secondary_len, secondary_offset),
    ] {
        push_u32(&mut tiff, attributes);
        push_u32(&mut tiff, size.try_into().expect("test JPEG fits u32"));
        push_u32(
            &mut tiff,
            offset.try_into().expect("test JPEG offset fits u32"),
        );
        push_u16(&mut tiff, 0);
        push_u16(&mut tiff, 0);
    }
    assert_eq!(tiff.len(), TIFF_LEN);

    let segment_len = 2 + 4 + tiff.len();
    let mut app2 = Vec::with_capacity(2 + segment_len);
    app2.extend_from_slice(&[0xFF, 0xE2]);
    // JPEG segment lengths are big-endian even when the MPF TIFF payload is
    // little-endian.
    app2.extend_from_slice(
        &u16::try_from(segment_len)
            .expect("MPF segment fits u16")
            .to_be_bytes(),
    );
    app2.extend_from_slice(b"MPF\0");
    app2.extend_from_slice(&tiff);
    app2
}

fn push_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}
