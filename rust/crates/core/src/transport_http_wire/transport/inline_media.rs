// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Media validation and encoding shared by local files, prefetched URLs, and
//! Hugging Face byte cells.
//!
//! Fetching and encoding are separate traits so alternate object stores,
//! credential policies, and media codecs do not fork endpoint logic.

use std::borrow::Cow;

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;

use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::Response;
use crate::model::exchange::measure::{FailureClass, ReportTypeOverride};
use crate::transport_http_wire::client::failure::{expired_total_deadline, is_read_idle_timeout};
use crate::transport_http_wire::models::RequestConfig;
use crate::transport_http_wire::transport::http_transport::HttpTransport;

/// Exact bytes and content type returned by a media fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedMedia {
    /// Exact response bytes.
    pub bytes: Bytes,
    /// Response Content-Type, when supplied.
    pub content_type: Option<String>,
}

/// Pluggable asynchronous byte fetcher used by inline-media preparation.
#[async_trait(?Send)]
pub trait MediaFetcher {
    /// Fetch one absolute HTTP(S) media URL.
    async fn fetch(&self, url: &str) -> Result<FetchedMedia, ErrorDetails>;
}

/// Conversion from fetched bytes to an endpoint-ready inline value.
pub trait InlineMediaEncoder {
    /// Validate and encode one fetched media object.
    fn encode(&self, fetched: &FetchedMedia) -> Result<String, ErrorDetails>;
}

/// Media fetcher backed by the shared Clock-injected HTTP transport.
pub struct HttpMediaFetcher<'a> {
    transport: &'a HttpTransport,
}

impl<'a> HttpMediaFetcher<'a> {
    /// Borrow one shared transport for media downloads.
    pub const fn new(transport: &'a HttpTransport) -> Self {
        Self { transport }
    }
}

#[async_trait(?Send)]
impl MediaFetcher for HttpMediaFetcher<'_> {
    async fn fetch(&self, url: &str) -> Result<FetchedMedia, ErrorDetails> {
        // HttpTransport owns the complete redirect chain and its trust, hop and
        // timeout limits. Never reinterpret a terminal 3xx or redacted Location.
        let record = self.transport.get(&RequestConfig::new(url)).await;
        if let Some(error) = record.error {
            // A configured body-limit refusal keeps its class through the
            // media wrapper so a caller with a tighter per-fetch bound (the
            // prefetch window) can tell "too large for this fetch" from a
            // failed download. The message is unchanged.
            let body_limit = matches!(
                error.report_type_override,
                Some(ReportTypeOverride::Class(FailureClass::ResponseBodyLimit))
            );
            // Media downloads propagate aiohttp's TimeoutError() repr. Generic
            // control-plane GETs retain their descriptive budget text, but it
            // must not leak through the dataset's media-download wrapper.
            let error = if error.kind == crate::model::exchange::measure::ErrorKind::Timeout
                && !is_read_idle_timeout(&error)
            {
                expired_total_deadline(error)
            } else {
                error
            };
            return Err(ErrorDetails::other(format!(
                "failed to download media URL: {}",
                error.message
            ))
            .caused_by(error.kind.report_type_name(), error.message)
            .classified_as(body_limit.then_some(FailureClass::ResponseBodyLimit)));
        }
        if record.status != Some(200) {
            return Err(ErrorDetails::http(
                record.status.unwrap_or(500),
                "media URL did not return HTTP 200",
            ));
        }
        record
            .responses
            .into_iter()
            .find_map(|response| match response {
                Response::Text(response) => Some(FetchedMedia {
                    bytes: response.body,
                    content_type: response.content_type,
                }),
                Response::Binary(response) => Some(FetchedMedia {
                    bytes: response.raw_bytes,
                    content_type: response.content_type,
                }),
                Response::Sse(_) | Response::AwsEventStream(_) => None,
            })
            .ok_or_else(|| ErrorDetails::other("media URL returned no body"))
    }
}

/// PNG/JPEG validator and data-URL encoder used by image retrieval.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageDataUrlEncoder;

impl InlineMediaEncoder for ImageDataUrlEncoder {
    fn encode(&self, fetched: &FetchedMedia) -> Result<String, ErrorDetails> {
        let format = image::guess_format(&fetched.bytes).map_err(|error| {
            ErrorDetails::other(format!(
                "failed to determine downloaded image format: {error}"
            ))
            .caused_by("image::ImageError", &error)
        })?;
        let prefix = match format {
            image::ImageFormat::Png => "data:image/png;base64,",
            image::ImageFormat::Jpeg => "data:image/jpeg;base64,",
            other => {
                return Err(ErrorDetails::other(format!(
                    "downloaded image format {other:?} is unsupported; expected PNG or JPEG"
                )));
            }
        };
        let normalized =
            reencode_image_with_pil_settings(&fetched.bytes, format).map_err(|error| {
                ErrorDetails::other(format!("downloaded image is invalid: {error}"))
                    .caused_by("image::ImageError", &error)
            })?;
        Ok(frame_base64(prefix, &normalized))
    }
}

/// Encode one decoded image with the Python oracle's deterministic settings.
///
/// PNG uses compression level 6 without an additional optimization pass. JPEG
/// uses quality 85 and converts every non-RGB input to RGB; the `image` crate's
/// RGB component sampling is 4:4:4, matching Pillow's `subsampling=0`.
pub fn encode_image_with_pil_settings(
    image: &image::DynamicImage,
    format: image::ImageFormat,
) -> Result<Vec<u8>, image::ImageError> {
    let mut encoded = Vec::new();
    match format {
        image::ImageFormat::Png => {
            image.write_with_encoder(image::codecs::png::PngEncoder::new_with_quality(
                &mut encoded,
                image::codecs::png::CompressionType::Level(6),
                image::codecs::png::FilterType::Adaptive,
            ))?
        }
        image::ImageFormat::Jpeg => {
            let image = rgb_image_for_jpeg(image);
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut encoded, 85)
                .encode_image(image.as_ref())?;
        }
        other => {
            let hint = image::error::ImageFormatHint::Exact(other);
            return Err(image::ImageError::Unsupported(
                image::error::UnsupportedError::from_format_and_kind(
                    hint.clone(),
                    image::error::UnsupportedErrorKind::Format(hint),
                ),
            ));
        }
    }
    Ok(encoded)
}

/// Encode 16-bit grayscale as PNG with its `tRNS` key, like Pillow's save of an
/// `I;16` image whose `info["transparency"]` holds the key.
///
/// The `image` crate's PNG encoder cannot write `tRNS`, and encoding the
/// key-expanded `LumaA16` instead emits color type 4, which Pillow reads back
/// as 8-bit RGBA. This writes color type 0, depth 16 and the key with the same
/// level-6, adaptive-filter settings as [`encode_image_with_pil_settings`].
pub fn encode_keyed_gray16_png(
    gray: &image::ImageBuffer<image::Luma<u16>, Vec<u16>>,
    transparency: u16,
) -> Result<Vec<u8>, image::ImageError> {
    let mut encoded = Vec::new();
    let mut encoder = png::Encoder::new(&mut encoded, gray.width(), gray.height());
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder.set_trns(transparency.to_be_bytes().to_vec());
    encoder.set_deflate_compression(png::DeflateCompression::Level(6));
    encoder.set_filter(png::Filter::Adaptive);
    let mut writer = encoder.write_header().map_err(png_encoding_error)?;
    let samples: Vec<u8> = gray
        .as_raw()
        .iter()
        .flat_map(|sample| sample.to_be_bytes())
        .collect();
    writer
        .write_image_data(&samples)
        .map_err(png_encoding_error)?;
    writer.finish().map_err(png_encoding_error)?;
    Ok(encoded)
}

/// Keep a `png` encoding failure in its own category: an I/O failure stays
/// [`image::ImageError::IoError`], and a format, parameter or limit failure is
/// an [`image::ImageError::Encoding`] error for PNG.
fn png_encoding_error(error: png::EncodingError) -> image::ImageError {
    match error {
        png::EncodingError::IoError(error) => image::ImageError::IoError(error),
        other => image::ImageError::Encoding(image::error::EncodingError::new(
            image::ImageFormat::Png.into(),
            other,
        )),
    }
}

/// Convert to RGB using Pillow's mode-specific integer grayscale semantics.
///
/// Pillow clips mode-I/I;16 samples to 0..255 instead of rescaling u16.
/// [`decode_image_with_pil_source_modes`] already turns a keyed 16-bit
/// grayscale PNG into `Luma16` (Pillow's `I;16`, key kept aside), so that
/// source clips here and its key never reaches RGB. A `LumaA16` that still
/// arrives from another decoder clips its luma the same way.
fn rgb_image_for_jpeg(image: &image::DynamicImage) -> Cow<'_, image::DynamicImage> {
    match image {
        image::DynamicImage::ImageRgb8(_) => Cow::Borrowed(image),
        image::DynamicImage::ImageLuma16(gray) => {
            Cow::Owned(image::DynamicImage::ImageRgb8(gray16_rgb_for_jpeg(gray)))
        }
        image::DynamicImage::ImageLumaA16(gray) => {
            let rgb = image::ImageBuffer::from_fn(gray.width(), gray.height(), |x, y| {
                image::Rgb([clip_to_u8(gray.get_pixel(x, y).0[0]); 3])
            });
            Cow::Owned(image::DynamicImage::ImageRgb8(rgb))
        }
        _ => Cow::Owned(image::DynamicImage::ImageRgb8(image.to_rgb8())),
    }
}

/// Pillow's `I;16` to `RGB` conversion: each sample clipped to 255, the way
/// [`encode_image_with_pil_settings`] converts a 16-bit grayscale image for
/// JPEG. A caller holding the gray buffer converts it here directly instead of
/// copying it into a [`image::DynamicImage`] first.
pub fn gray16_rgb_for_jpeg(
    gray: &image::ImageBuffer<image::Luma<u16>, Vec<u16>>,
) -> image::RgbImage {
    image::ImageBuffer::from_fn(gray.width(), gray.height(), |x, y| {
        image::Rgb([clip_to_u8(gray.get_pixel(x, y).0[0]); 3])
    })
}

/// Pillow's mode-I/`I;16` to 8-bit conversion: the sample clipped to 255.
fn clip_to_u8(sample: u16) -> u8 {
    sample.min(u16::from(u8::MAX)) as u8
}

/// Decode `raw` and apply Pillow's PNG source-mode reduction.
///
/// Every image-source decoder (local, downloaded, Hugging Face and synthetic
/// sources) must come through here before encoding. A PNG output of a keyed
/// 16-bit grayscale source must also keep its key: pair the `Luma16` this
/// returns with [`png_gray16_transparency`] and [`encode_keyed_gray16_png`],
/// as [`reencode_image_with_pil_settings`] does.
///
/// Pillow loads 16-bit RGB, RGBA and grayscale-alpha PNGs as
/// 8-bit `RGB`/`RGBA` by keeping each sample's high byte, while the `image`
/// crate keeps 16-bit samples that a later RGB conversion would rescale by
/// `/257` instead. Reduce those variants the way Pillow does. Plain 16-bit
/// grayscale stays 16-bit (`I;16`). So does 16-bit grayscale with a `tRNS`
/// key: Pillow keeps it `I;16` with the key in `info["transparency"]`, so the
/// `image` crate's key-expanded alpha is dropped here and
/// [`png_gray16_transparency`] reads the key for PNG output.
pub fn decode_image_with_pil_source_modes(
    raw: &[u8],
    format: Option<image::ImageFormat>,
) -> Result<image::DynamicImage, image::ImageError> {
    let decoded = load_with_limits(raw, format, image::Limits::default())?;
    Ok(reduce_to_pil_source_mode(raw, decoded))
}

/// Decode `raw` (its format named or sniffed) under `limits`.
///
/// With [`image::Limits::default`] this is exactly `image::load_from_memory`
/// (or `load_from_memory_with_format`), which use those limits.
fn load_with_limits(
    raw: &[u8],
    format: Option<image::ImageFormat>,
    limits: image::Limits,
) -> Result<image::DynamicImage, image::ImageError> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(raw));
    match format {
        Some(format) => reader.set_format(format),
        None => {
            reader = reader
                .with_guessed_format()
                .map_err(image::ImageError::IoError)?
        }
    }
    reader.limits(limits);
    reader.decode()
}

/// Apply Pillow's PNG source-mode reduction to an already decoded image.
fn reduce_to_pil_source_mode(raw: &[u8], decoded: image::DynamicImage) -> image::DynamicImage {
    fn high_byte(sample: u16) -> u8 {
        (sample >> 8) as u8
    }
    match decoded {
        image::DynamicImage::ImageRgb16(rgb) => image::DynamicImage::ImageRgb8(
            image::ImageBuffer::from_fn(rgb.width(), rgb.height(), |x, y| {
                image::Rgb(rgb.get_pixel(x, y).0.map(high_byte))
            }),
        ),
        image::DynamicImage::ImageRgba16(rgba) => image::DynamicImage::ImageRgba8(
            image::ImageBuffer::from_fn(rgba.width(), rgba.height(), |x, y| {
                image::Rgba(rgba.get_pixel(x, y).0.map(high_byte))
            }),
        ),
        // PNG color type 4 is grayscale-alpha; color type 0 only reaches
        // `LumaA16` through a `tRNS` key.
        image::DynamicImage::ImageLumaA16(gray) if png_color_type(raw) == Some(0) => {
            image::DynamicImage::ImageLuma16(image::ImageBuffer::from_fn(
                gray.width(),
                gray.height(),
                |x, y| image::Luma([gray.get_pixel(x, y).0[0]]),
            ))
        }
        image::DynamicImage::ImageLumaA16(gray) if png_color_type(raw) == Some(4) => {
            image::DynamicImage::ImageRgba8(image::ImageBuffer::from_fn(
                gray.width(),
                gray.height(),
                |x, y| {
                    let [luma, alpha] = gray.get_pixel(x, y).0.map(high_byte);
                    image::Rgba([luma, luma, luma, alpha])
                },
            ))
        }
        other => other,
    }
}

/// The PNG IHDR color type of `raw`, or `None` when it is not a PNG.
fn png_color_type(raw: &[u8]) -> Option<u8> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if raw.starts_with(SIGNATURE) && raw.get(12..16) == Some(b"IHDR".as_slice()) {
        raw.get(25).copied()
    } else {
        None
    }
}

/// The `tRNS` key of a 16-bit grayscale PNG (color type 0), or `None` for any
/// other input or a PNG without a well-formed key before its image data.
pub fn png_gray16_transparency(raw: &[u8]) -> Option<u16> {
    if png_color_type(raw) != Some(0) || raw.get(24) != Some(&16) {
        return None;
    }
    let mut offset = 8_usize;
    while let Some(header) = raw.get(offset..offset.checked_add(8)?) {
        let length = usize::try_from(u32::from_be_bytes(header[..4].try_into().ok()?)).ok()?;
        let data = offset.checked_add(8)?;
        match &header[4..] {
            // Pillow reads the first two bytes of a grayscale `tRNS` chunk even
            // when a non-conformant file makes it longer.
            b"tRNS" if length >= 2 => {
                return Some(u16::from_be_bytes(
                    raw.get(data..data + 2)?.try_into().ok()?,
                ));
            }
            b"IDAT" | b"IEND" => return None,
            _ => offset = data.checked_add(length)?.checked_add(4)?,
        }
    }
    None
}

/// Decode and re-encode PNG or JPEG source bytes with the oracle's settings.
pub fn reencode_image_with_pil_settings(
    raw: &[u8],
    format: image::ImageFormat,
) -> Result<Vec<u8>, image::ImageError> {
    let decoded = decode_image_with_pil_source_modes(raw, Some(format))?;
    match (&decoded, format, png_gray16_transparency(raw)) {
        (image::DynamicImage::ImageLuma16(gray), image::ImageFormat::Png, Some(key)) => {
            encode_keyed_gray16_png(gray, key)
        }
        _ => encode_image_with_pil_settings(&decoded, format),
    }
}

/// Decode any enabled image source format from a Hugging Face byte cell and
/// normalize it to an RGB JPEG.
///
/// This is the Hugging Face byte-cell normalization, which the oracle performs
/// with `PIL.Image.open` on any cell Pillow can read. Its only size guard is
/// therefore Pillow's decompression-bomb bound ([`PIL_MAX_DECODED_PIXELS`]),
/// checked from the header before any raster is allocated, not the `image`
/// crate's default 512 MiB allocation limit: that limit refused RGBA images
/// from about 134 megapixels and 16-bit ones from about 67 megapixels, all of
/// which Pillow reads. Local and downloaded images keep the default limit
/// through [`reencode_image_with_pil_settings`].
pub fn reencode_hf_image_as_jpeg(raw: &[u8]) -> Result<Vec<u8>, image::ImageError> {
    let decoded = decode_hf_image(raw)?;
    let decoded = reduce_to_pil_source_mode(raw, decoded);
    encode_image_with_pil_settings(&decoded, image::ImageFormat::Jpeg)
}

/// Decode one Hugging Face cell under its header-derived limits
/// ([`hf_decode_limits`]) with a single decoder.
///
/// The header is read once, by the decoder that then decodes the image: the
/// JPEG decoder copies its whole source on construction, so a second
/// construction would copy it again. The limits are applied in the order
/// `ImageReader::decode` applies them: the raster is reserved out of the cap
/// first, then the decoder sizes its own buffers (TIFF's strip and IFD buffers)
/// from what remains.
///
/// The PNG decoder accepts limits only at construction, so a PNG cell, whose
/// construction copies nothing, is decoded again by a reader built with the
/// derived limits.
fn decode_hf_image(raw: &[u8]) -> Result<image::DynamicImage, image::ImageError> {
    use image::ImageDecoder as _;
    let reader = image::ImageReader::new(std::io::Cursor::new(raw))
        .with_guessed_format()
        .map_err(image::ImageError::IoError)?;
    let format = reader.format();
    // The decoder copies the whole source into its own buffer on construction,
    // and `into_dimensions` constructs it too, so the pixel check cannot avoid
    // that copy here; `jpeg_normalization_estimate` accounts for it instead.
    let mut decoder = reader.into_decoder()?;
    let mut limits = hf_decode_limits(&decoder, format, raw.len())?;
    if format == Some(image::ImageFormat::Png) {
        drop(decoder);
        return load_with_limits(raw, format, limits);
    }
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    image::DynamicImage::from_decoder(decoder)
}

/// The decode limits for one HF cell, from its header as `decoder` read it
/// under the default limits.
///
/// A header past [`PIL_MAX_DECODED_PIXELS`] is refused here, before any raster
/// exists. Otherwise the allocation cap is the larger of the default 512 MiB
/// and what the declared raster itself needs: twice the raster, and for TIFF
/// three rasters plus the source (`source_len`). `ImageReader::decode` reserves
/// the raster out of the cap before the TIFF decoder sizes its own buffers from
/// the rest: an output buffer of up to four thirds of the raster (CMYK) and a
/// chunk buffer of up to the source, so a smaller cap refuses every strip of a
/// large TIFF. The cap still guards what the pixel count does not describe: a
/// GIF frame larger than its logical screen, or a compressed PNG `iCCP`
/// profile, is refused at the default 512 MiB cap for any image whose own
/// raster is smaller than that; Pillow refuses both too.
fn hf_decode_limits(
    decoder: &impl image::ImageDecoder,
    format: Option<image::ImageFormat>,
    source_len: usize,
) -> Result<image::Limits, image::ImageError> {
    let (width, height) = decoder.dimensions();
    if u64::from(width) * u64::from(height) > PIL_MAX_DECODED_PIXELS {
        return Err(image::ImageError::Limits(
            image::error::LimitError::from_kind(image::error::LimitErrorKind::DimensionError),
        ));
    }
    let raster = decoder.total_bytes();
    let needed = if format == Some(image::ImageFormat::Tiff) {
        raster
            .saturating_mul(3)
            .saturating_add(u64::try_from(source_len).unwrap_or(u64::MAX))
    } else {
        raster.saturating_mul(2)
    };
    let mut limits = image::Limits::default();
    let default_cap = limits.max_alloc.unwrap_or(u64::MAX);
    limits.max_alloc = Some(default_cap.max(needed));
    Ok(limits)
}

/// Pillow's decompression-bomb error threshold: `2 * Image.MAX_IMAGE_PIXELS`,
/// with `MAX_IMAGE_PIXELS = 1024 * 1024 * 1024 // 4 // 3`.
///
/// Pillow raises `DecompressionBombError` above this pixel count and only
/// warns between `MAX_IMAGE_PIXELS` and it, so this is the largest image the
/// oracle reads.
pub const PIL_MAX_DECODED_PIXELS: u64 = 2 * (1024 * 1024 * 1024 / 4 / 3);

/// Estimate, from an image header, of the bytes one [`reencode_hf_image_as_jpeg`]
/// call holds at once and of the output it leaves behind.
///
/// `header` is the start of the encoded image, or all of it; `source_len` is
/// the full encoded length, which the caller also holds while normalizing.
/// The working set adds the source; the decoded raster; the decoder's own
/// buffers (for JPEG, eight bytes per pixel, which covers progressive
/// coefficient storage for up to four components, plus a second whole copy of
/// the source, which the decoder reads into its own buffer on construction;
/// for TIFF, one more raster, which it decodes into an internal copy); a
/// converted copy of up to four bytes per pixel (the 16-to-8-bit reduction or
/// the RGB conversion; an RGB8 source needs neither); and four bytes per pixel
/// for the JPEG output, its base64 data URL and one owned copy of that URL.
/// Arithmetic saturates. These allowances are calibrated against measured
/// peaks of the `image` decoders; they are an estimate, not an allocation
/// bound.
///
/// An image past [`PIL_MAX_DECODED_PIXELS`] is rejected before decoding, so it
/// weighs the caller's source plus, for JPEG, the copy its decoder already made
/// to reach the header, and leaves nothing. `None` means the header is not
/// readable from `header`: it may be truncated, or not an image at all.
#[must_use]
pub fn jpeg_normalization_estimate(
    header: &[u8],
    source_len: u64,
) -> Option<JpegNormalizationEstimate> {
    use image::ImageDecoder as _;
    let reader = image::ImageReader::new(std::io::Cursor::new(header))
        .with_guessed_format()
        .ok()?;
    let format = reader.format()?;
    let decoder = reader.into_decoder().ok()?;
    let (width, height) = decoder.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    if pixels > PIL_MAX_DECODED_PIXELS {
        // A JPEG decoder has already copied the whole source into its own buffer
        // to reach this header, so a rejected row holds the source twice; a PNG
        // decoder constructs without copying, so it holds it once.
        let copies = if format == image::ImageFormat::Jpeg {
            2
        } else {
            1
        };
        return Some(JpegNormalizationEstimate {
            working_set_bytes: source_len.saturating_mul(copies),
            retained_bytes: 0,
        });
    }
    let raster = decoder.total_bytes();
    let decoder_buffers = match format {
        image::ImageFormat::Jpeg => pixels.saturating_mul(8).saturating_add(source_len),
        image::ImageFormat::Tiff => raster,
        _ => 0,
    };
    let conversion = if decoder.color_type() == image::ColorType::Rgb8 {
        0
    } else {
        pixels.saturating_mul(4)
    };
    Some(JpegNormalizationEstimate {
        working_set_bytes: source_len
            .saturating_add(raster)
            .saturating_add(decoder_buffers)
            .saturating_add(conversion)
            .saturating_add(pixels.saturating_mul(4)),
        retained_bytes: jpeg_data_url_retained_bytes(pixels, source_len),
    })
}

/// [`jpeg_normalization_estimate`] for one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegNormalizationEstimate {
    /// Bytes held at once while the image normalizes.
    pub working_set_bytes: u64,
    /// Bytes of the JPEG data URL the normalization leaves behind.
    pub retained_bytes: u64,
}

/// Estimated base64 data-URL bytes of a quality-85 4:4:4 JPEG: four thirds of
/// the smaller of two bytes per pixel and one and a half times the source.
///
/// Measured outputs stayed under both: 1.58 bytes per pixel for pure noise,
/// 0.56-0.59 for 12 MP noise-textured gradients, and 1.31 times a quality-75
/// JPEG source.
fn jpeg_data_url_retained_bytes(pixels: u64, source_len: u64) -> u64 {
    pixels
        .saturating_mul(2)
        .min(source_len.saturating_mul(3) / 2)
        .saturating_mul(4)
        / 3
}

/// Frame `raw` as `prefix` followed by its standard base64 text, in one buffer.
///
/// `format!("{prefix}{}", STANDARD.encode(raw))` allocates the base64 text and
/// then allocates the framed string and copies the base64 into it, so a fetched
/// image is written twice and held twice. Reserving the exact framed length and
/// encoding straight into the buffer keeps this to one allocation. The dataset
/// crate owns the same helper for its local-file and Hugging Face encoders; this
/// crate is the lower dependency and cannot import it, so the framing is stated
/// once here for the fetch path.
fn frame_base64(prefix: &str, raw: &[u8]) -> String {
    let encoded = base64::encoded_len(raw.len(), true).unwrap_or(0);
    let mut framed = String::with_capacity(prefix.len().saturating_add(encoded));
    framed.push_str(prefix);
    STANDARD.encode_string(raw, &mut framed);
    framed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_image(format: image::ImageFormat) -> Vec<u8> {
        let image = image::DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
            2,
            1,
            image::Rgb([7, 8, 9]),
        ));
        let mut encoded = std::io::Cursor::new(Vec::new());
        image.write_to(&mut encoded, format).unwrap();
        encoded.into_inner()
    }

    #[test]
    fn downloaded_mpo_is_inlined_as_single_frame_primary_jpeg() {
        let fetched = FetchedMedia {
            bytes: Bytes::from(aiperf_test_support::media::two_frame_mpo()),
            content_type: Some("image/jpeg".into()),
        };
        let encoded = ImageDataUrlEncoder.encode(&fetched).unwrap();
        assert!(encoded.starts_with("data:image/jpeg;base64,"));
        let payload = encoded.split_once(',').unwrap().1;
        let decoded = STANDARD.decode(payload).unwrap();
        aiperf_test_support::media::assert_single_frame_primary_jpeg(&decoded);
    }

    #[test]
    fn non_multi_frame_mpf_uses_ordinary_jpeg_reencoding() {
        let mut mpo = aiperf_test_support::media::two_frame_mpo();
        let tiff = mpo.windows(4).position(|bytes| bytes == b"MPF\0").unwrap() + 4;
        let count_entry = (tiff..mpo.len())
            .find(|offset| mpo.get(*offset..*offset + 8) == Some(&[0x01, 0xB0, 4, 0, 1, 0, 0, 0]))
            .unwrap();
        for count in [0_u32, 1] {
            mpo[count_entry + 8..count_entry + 12].copy_from_slice(&count.to_le_bytes());
            let fetched = FetchedMedia {
                bytes: Bytes::from(mpo.clone()),
                content_type: Some("image/jpeg".into()),
            };
            let encoded = ImageDataUrlEncoder.encode(&fetched).unwrap();
            let payload = STANDARD.decode(encoded.split_once(',').unwrap().1).unwrap();
            assert_ne!(payload, mpo);
            aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
        }
    }

    #[test]
    fn downloaded_images_reencode_with_pil_settings() {
        for format in [image::ImageFormat::Png, image::ImageFormat::Jpeg] {
            let raw = solid_image(format);
            let fetched = FetchedMedia {
                bytes: Bytes::from(raw.clone()),
                content_type: None,
            };
            let encoded = ImageDataUrlEncoder.encode(&fetched).unwrap();
            let payload = STANDARD.decode(encoded.split_once(',').unwrap().1).unwrap();
            assert_ne!(
                payload, raw,
                "downloaded source bytes must not pass through"
            );
            match format {
                image::ImageFormat::Png => {
                    aiperf_test_support::media::assert_pil_png_compression(&payload)
                }
                image::ImageFormat::Jpeg => {
                    aiperf_test_support::media::assert_pil_jpeg_settings(&payload)
                }
                _ => panic!("unexpected test case"),
            }
        }
    }

    #[test]
    fn jpeg_conversion_clips_16bit_grayscale_like_pillow() {
        let gray = image::DynamicImage::ImageLuma16(
            image::ImageBuffer::from_raw(5, 1, vec![0, 255, 256, 40_000, 65_535]).unwrap(),
        );
        let rgb = rgb_image_for_jpeg(&gray);
        let image::DynamicImage::ImageRgb8(rgb) = rgb.as_ref() else {
            panic!("16-bit grayscale must become RGB")
        };
        let values: Vec<u8> = rgb.pixels().map(|pixel| pixel[0]).collect();
        assert_eq!(values, [0, 255, 255, 255, 255]);
        assert!(
            rgb.pixels()
                .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2])
        );
    }

    /// Append one PNG chunk: length, type, data and CRC over type and data.
    fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut checked = kind.to_vec();
        checked.extend_from_slice(data);
        out.extend_from_slice(&crc32fast::hash(&checked).to_be_bytes());
    }

    /// One-row PNG with explicit color type/depth and optional `tRNS` key,
    /// the way Pillow's PNG plugin would read it.
    fn png_source(
        depth: u8,
        color_type: u8,
        samples: &[u16],
        transparency: Option<u16>,
    ) -> Vec<u8> {
        use std::io::Write as _;

        let channels = match color_type {
            0 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            other => panic!("unsupported color type {other}"),
        };
        let width = samples.len() / channels;
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&(width as u32).to_be_bytes());
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&[depth, color_type, 0, 0, 0]);
        let mut row = vec![0_u8];
        for sample in samples {
            row.extend_from_slice(&sample.to_be_bytes());
        }
        let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        zlib.write_all(&row).unwrap();
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png_chunk(&mut png, b"IHDR", &ihdr);
        if let Some(key) = transparency {
            png_chunk(&mut png, b"tRNS", &key.to_be_bytes());
        }
        png_chunk(&mut png, b"IDAT", &zlib.finish().unwrap());
        png_chunk(&mut png, b"IEND", &[]);
        png
    }

    /// A real JPEG whose SOF0 is patched to declare the given dimensions, so the
    /// header stays structurally valid while the raster it names is huge.
    fn jpeg_header_only(width: u16, height: u16) -> Vec<u8> {
        let mut encoded = Vec::new();
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(1, 1, image::Rgb([0, 0, 0])))
            .write_to(
                &mut std::io::Cursor::new(&mut encoded),
                image::ImageFormat::Jpeg,
            )
            .expect("encode a JPEG");
        let sof = encoded
            .windows(2)
            .position(|pair| pair == [0xFF, 0xC0])
            .expect("JPEG carries a SOF0 marker");
        encoded[sof + 5..sof + 7].copy_from_slice(&height.to_be_bytes());
        encoded[sof + 7..sof + 9].copy_from_slice(&width.to_be_bytes());
        encoded
    }

    /// A PNG whose IHDR declares `width` x `height` with `color_type` 8-bit
    /// samples, followed by an IDAT that is not valid zlib: the header is
    /// readable, so size checks run, and decoding fails right after allocating.
    fn png_header_only(width: u32, height: u32, color_type: u8) -> Vec<u8> {
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png_chunk(&mut png, b"IHDR", &ihdr);
        png_chunk(&mut png, b"IDAT", b"not zlib");
        png_chunk(&mut png, b"IEND", &[]);
        png
    }

    /// The constant is Pillow's `2 * MAX_IMAGE_PIXELS`, spelled out.
    #[test]
    fn pil_decoded_pixel_bound_is_pillows_bomb_error_threshold() {
        assert_eq!(PIL_MAX_DECODED_PIXELS, 178_956_970);
    }

    /// An HF cell past Pillow's bomb threshold is refused from its header,
    /// before any raster exists, and so is the dimension-limit error a caller
    /// can tell apart from a corrupt image.
    #[test]
    fn hf_jpeg_normalization_refuses_pillow_decompression_bombs_from_the_header() {
        // 13_378 x 13_378 is 178_970_884 pixels, just past the threshold.
        let bomb = png_header_only(13_378, 13_378, 6);
        let error = reencode_hf_image_as_jpeg(&bomb).expect_err("a bomb is refused");
        assert!(
            matches!(&error, image::ImageError::Limits(limit)
                if limit.kind() == image::error::LimitErrorKind::DimensionError),
            "{error:?}"
        );
    }

    /// An HF cell whose RGBA raster exceeds the `image` crate's default 512 MiB
    /// allocation limit, but which Pillow reads, is not refused for its size:
    /// decoding proceeds and fails only on this fixture's invalid pixel data.
    /// The default-limit decoder used by local and downloaded images reports
    /// the allocation limit for the same bytes.
    #[test]
    fn hf_jpeg_normalization_admits_images_past_the_default_allocation_limit() {
        // 11_700 x 11_700 RGBA is 547_560_000 bytes (> 512 MiB) and
        // 136_890_000 pixels (< Pillow's threshold).
        let large = png_header_only(11_700, 11_700, 6);
        let error = reencode_hf_image_as_jpeg(&large).expect_err("the pixel data is invalid");
        assert!(
            !matches!(error, image::ImageError::Limits(_)),
            "a Pillow-readable size must not be refused: {error:?}"
        );
        let default_limit = decode_image_with_pil_source_modes(&large, None)
            .expect_err("the default allocation limit refuses it");
        assert!(
            matches!(default_limit, image::ImageError::Limits(_)),
            "control: the default limit must refuse this raster: {default_limit:?}"
        );
    }

    /// The limits [`decode_hf_image`] derives for `raw`, from its header.
    fn hf_limits(raw: &[u8]) -> Result<image::Limits, image::ImageError> {
        let reader = image::ImageReader::new(std::io::Cursor::new(raw))
            .with_guessed_format()
            .unwrap();
        let format = reader.format();
        let decoder = reader.into_decoder()?;
        hf_decode_limits(&decoder, format, raw.len())
    }

    /// A single-strip uncompressed RGB8 TIFF header: `width` x `height`, the
    /// strip's declared byte count, and none of its pixel data.
    fn tiff_header_only(width: u32, height: u32) -> Vec<u8> {
        let strip_bytes = width * height * 3;
        let entries: [(u16, u16, u32); 10] = [
            (256, 4, width),       // ImageWidth
            (257, 4, height),      // ImageLength
            (258, 3, 8),           // BitsPerSample (one value; patched below)
            (259, 3, 1),           // Compression: none
            (262, 3, 2),           // PhotometricInterpretation: RGB
            (273, 4, 0),           // StripOffsets (patched below)
            (277, 3, 3),           // SamplesPerPixel
            (278, 4, height),      // RowsPerStrip
            (279, 4, strip_bytes), // StripByteCounts
            (284, 3, 1),           // PlanarConfiguration: chunky
        ];
        let ifd_len = 2 + entries.len() * 12 + 4;
        let bits_offset = 8 + ifd_len as u32;
        let strip_offset = bits_offset + 6;
        let mut tiff = b"II*\0".to_vec();
        tiff.extend_from_slice(&8_u32.to_le_bytes());
        tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, kind, value) in entries {
            let (count, value) = match tag {
                258 => (3, bits_offset),
                273 => (1, strip_offset),
                _ => (1, value),
            };
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&kind.to_le_bytes());
            tiff.extend_from_slice(&(count as u32).to_le_bytes());
            if kind == 3 && count == 1 {
                tiff.extend_from_slice(&(value as u16).to_le_bytes());
                tiff.extend_from_slice(&[0, 0]);
            } else {
                tiff.extend_from_slice(&value.to_le_bytes());
            }
        }
        tiff.extend_from_slice(&0_u32.to_le_bytes());
        for _ in 0..3 {
            tiff.extend_from_slice(&8_u16.to_le_bytes());
        }
        tiff.extend_from_slice(&[0; 16]);
        tiff
    }

    /// A TIFF whose raster is past a quarter of the default cap is not refused
    /// for its size: the decoder sizes its strip buffer from what the reserved
    /// raster leaves of the cap, and twice the raster would leave nothing.
    #[test]
    fn hf_jpeg_normalization_admits_large_tiffs() {
        // 10_000 x 10_000 RGB8 is 300_000_000 bytes, one strip.
        let tiff = tiff_header_only(10_000, 10_000);
        let raster = 300_000_000_u64;
        let error = reencode_hf_image_as_jpeg(&tiff).expect_err("the strip data is missing");
        assert!(
            !matches!(error, image::ImageError::Limits(_)),
            "a Pillow-readable TIFF must not be refused: {error:?}"
        );
        for cap in [512 * 1024 * 1024, 2 * raster] {
            let mut limits = image::Limits::default();
            limits.max_alloc = Some(cap);
            let refused = load_with_limits(&tiff, None, limits)
                .expect_err("control: a smaller cap leaves no strip buffer");
            assert!(
                matches!(refused, image::ImageError::Limits(_)),
                "control: a cap of {cap} must refuse this TIFF: {refused:?}"
            );
        }
        assert_eq!(
            hf_limits(&tiff).unwrap().max_alloc,
            Some(3 * raster + tiff.len() as u64)
        );
    }

    /// A small valid TIFF normalizes to a decodable JPEG of the same size
    /// through the shared decoder, which has its limits set twice (the default
    /// ones by `into_decoder`, the derived ones after the raster is reserved)
    /// before it reads any pixels.
    #[test]
    fn hf_jpeg_normalization_decodes_a_small_valid_tiff() {
        let mut tiff = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            8,
            4,
            image::Rgba([200, 30, 40, 255]),
        ))
        .write_to(
            &mut std::io::Cursor::new(&mut tiff),
            image::ImageFormat::Tiff,
        )
        .unwrap();
        let jpeg = reencode_hf_image_as_jpeg(&tiff).unwrap();
        let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)
            .unwrap()
            .to_rgb8();
        assert_eq!(decoded.dimensions(), (8, 4));
        let [red, green, blue] = decoded.get_pixel(0, 0).0;
        assert!(
            red > 150 && green < 100 && blue < 100,
            "the TIFF's reddish color survives normalization: {:?}",
            decoded.get_pixel(0, 0)
        );
    }

    /// The estimate reads only the header and counts the source, the raster,
    /// the decoder's own buffers (JPEG coefficients, TIFF's internal copy), a
    /// conversion copy unless the source is already RGB8, and the output
    /// allowance; the retained output is the JPEG data-URL allowance.
    #[test]
    fn jpeg_normalization_is_estimated_from_the_header() {
        let working_set = |header: &[u8], source_len: u64| {
            jpeg_normalization_estimate(header, source_len)
                .map(|estimate| estimate.working_set_bytes)
        };
        let mut rgba = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::new(64, 32))
            .write_to(
                &mut std::io::Cursor::new(&mut rgba),
                image::ImageFormat::Png,
            )
            .unwrap();
        let pixels = 64 * 32;
        assert_eq!(
            jpeg_normalization_estimate(&rgba, 1_000),
            Some(JpegNormalizationEstimate {
                working_set_bytes: 1_000 + 4 * pixels + 4 * pixels + 4 * pixels,
                retained_bytes: 1_500 * 4 / 3,
            })
        );

        let rgb = solid_image(image::ImageFormat::Jpeg);
        let (width, height) = image::load_from_memory(&rgb)
            .unwrap()
            .to_rgb8()
            .dimensions();
        let pixels = u64::from(width) * u64::from(height);
        assert_eq!(
            working_set(&rgb, rgb.len() as u64),
            Some(2 * rgb.len() as u64 + 3 * pixels + 8 * pixels + 4 * pixels),
            "an RGB8 JPEG needs the decoder's copy of its source and its coefficient \
             buffers but no conversion copy"
        );
        // The decoder's copy of its source scales with the source, not the
        // pixels, so a large source of a small image weighs twice its length.
        let large_source = 8 * 1024 * 1024;
        assert_eq!(
            working_set(&rgb, large_source),
            Some(2 * large_source + 3 * pixels + 8 * pixels + 4 * pixels)
        );

        let mut tiff = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::new(8, 4))
            .write_to(
                &mut std::io::Cursor::new(&mut tiff),
                image::ImageFormat::Tiff,
            )
            .unwrap();
        assert_eq!(
            working_set(&tiff, 10),
            Some(10 + 2 * (4 * 32) + 4 * 32 + 4 * 32),
            "TIFF decodes through an internal copy of the raster"
        );

        // A large source leaves at most two bytes per pixel of JPEG.
        assert_eq!(
            jpeg_normalization_estimate(&rgba, 1_000_000).map(|estimate| estimate.retained_bytes),
            Some(2 * (64 * 32) * 4 / 3)
        );

        // A PNG header past Pillow's threshold weighs only its source, since a
        // PNG decoder constructs without copying and the normalization refuses
        // it before decoding, and leaves nothing.
        let bomb = png_header_only(13_378, 13_378, 6);
        assert_eq!(
            jpeg_normalization_estimate(&bomb, 77),
            Some(JpegNormalizationEstimate {
                working_set_bytes: 77,
                retained_bytes: 0,
            })
        );

        // A JPEG past Pillow's threshold weighs its source twice: its decoder
        // has already copied the source into its own buffer to reach the header.
        let jpeg_bomb = jpeg_header_only(13_378, 13_378);
        assert_eq!(
            jpeg_normalization_estimate(&jpeg_bomb, 77),
            Some(JpegNormalizationEstimate {
                working_set_bytes: 77 * 2,
                retained_bytes: 0,
            })
        );

        // Huge but admissible dimensions are read under the default limits
        // and do not overflow.
        let large = png_header_only(11_700, 11_700, 6);
        assert_eq!(working_set(&large, u64::MAX), Some(u64::MAX));

        assert_eq!(working_set(b"not an image", 9), None);
        assert_eq!(
            working_set(&rgba[..12], 9),
            None,
            "a header cut before IHDR is unreadable"
        );
    }

    /// An HF cell's allocation cap is the default 512 MiB unless its own raster
    /// needs more, in which case it is twice the declared raster (TIFF's is
    /// covered by `hf_jpeg_normalization_admits_large_tiffs`).
    #[test]
    fn hf_decode_limits_keep_the_default_cap_unless_the_raster_needs_more() {
        let default_cap = image::Limits::default().max_alloc;
        assert_eq!(default_cap, Some(512 * 1024 * 1024));
        let small = png_header_only(64, 32, 6);
        assert_eq!(hf_limits(&small).unwrap().max_alloc, default_cap);
        let large = png_header_only(11_700, 11_700, 6);
        assert_eq!(
            hf_limits(&large).unwrap().max_alloc,
            Some(2 * 11_700 * 11_700 * 4)
        );
    }

    /// A GIF frame far larger than its 1x1 logical screen is refused by the
    /// allocation cap before its frame buffer exists, as the default limits
    /// also refuse it (Pillow refuses it as a decompression bomb). The pixel
    /// check alone sees only the screen.
    #[test]
    fn hf_jpeg_normalization_refuses_a_gif_frame_past_its_screen() {
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&1_u16.to_le_bytes());
        gif.extend_from_slice(&1_u16.to_le_bytes());
        gif.extend_from_slice(&[0x80, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF]);
        gif.push(0x2C);
        for field in [0_u16, 0, 16_000, 16_000] {
            gif.extend_from_slice(&field.to_le_bytes());
        }
        gif.push(0);
        // LZW minimum code size 2, one sub-block holding clear + end codes.
        gif.extend_from_slice(&[2, 1, 0b0010_1100, 0, 0x3B]);
        let error = reencode_hf_image_as_jpeg(&gif).expect_err("an oversized frame is refused");
        assert!(
            matches!(error, image::ImageError::Limits(_)),
            "the frame must hit the allocation cap: {error:?}"
        );
    }

    /// Pillow 13.0.0 reads a 16-bit grayscale PNG as `I;16` even when a `tRNS`
    /// key is present, so its JPEG conversion clips every sample to 255. The
    /// `image` crate expands the key into an alpha channel; rescaling that
    /// luma would turn 40000 into 156 instead of Pillow's 255.
    #[test]
    fn gray16_transparency_key_png_converts_to_jpeg_like_pillow_i16() {
        for (name, key) in [("opaque", 5_u16), ("keyed sample", 0)] {
            let raw = png_source(16, 0, &[40_000, 0], Some(key));
            let decoded =
                decode_image_with_pil_source_modes(&raw, Some(image::ImageFormat::Png)).unwrap();
            let rgb = rgb_image_for_jpeg(&decoded);
            let image::DynamicImage::ImageRgb8(rgb) = rgb.as_ref() else {
                panic!("{name}: JPEG input must be RGB")
            };
            let values: Vec<u8> = rgb.pixels().map(|pixel| pixel[0]).collect();
            assert_eq!(values, [255, 0], "{name}");

            let jpeg = reencode_hf_image_as_jpeg(&raw).unwrap();
            let decoded = image::load_from_memory_with_format(&jpeg, image::ImageFormat::Jpeg)
                .unwrap()
                .to_rgb8();
            assert!(
                decoded
                    .get_pixel(0, 0)
                    .0
                    .iter()
                    .all(|channel| *channel >= 250),
                "{name}: {:?}",
                decoded.get_pixel(0, 0)
            );
        }
    }

    /// A `png` encoding failure that is not I/O keeps its category: a
    /// zero-size raster is a format error, not an I/O error, while a real I/O
    /// failure stays one.
    #[test]
    fn keyed_gray16_png_encoding_errors_keep_their_category() {
        let empty = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::new(0, 0);
        let error = encode_keyed_gray16_png(&empty, 0).expect_err("a zero-size raster");
        assert!(
            matches!(error, image::ImageError::Encoding(_)),
            "a format failure is an encoding error: {error:?}"
        );
        let io = png_encoding_error(png::EncodingError::IoError(std::io::Error::other("disk")));
        assert!(
            matches!(io, image::ImageError::IoError(_)),
            "an I/O failure stays an I/O error: {io:?}"
        );
    }

    /// Pillow keeps a keyed 16-bit grayscale PNG as `I;16` with the key in
    /// `info["transparency"]`, and the oracle's PNG save writes both back. The
    /// re-encode must keep color type 0, depth 16, the samples and the key:
    /// color type 4 reads back in Pillow as 8-bit RGBA, turning 40000 into 156.
    #[test]
    fn keyed_gray16_png_reencodes_as_i16_with_its_transparency_key() {
        for (name, key) in [("opaque", 5_u16), ("keyed sample", 0)] {
            let raw = png_source(16, 0, &[40_000, 0], Some(key));
            let png = reencode_image_with_pil_settings(&raw, image::ImageFormat::Png).unwrap();
            assert_eq!((png[24], png[25]), (16, 0), "{name}: IHDR depth/color type");
            assert_eq!(png_gray16_transparency(&png), Some(key), "{name}: tRNS key");
            assert_eq!(
                image::load_from_memory_with_format(&png, image::ImageFormat::Png).unwrap(),
                image::load_from_memory_with_format(&raw, image::ImageFormat::Png).unwrap(),
                "{name}: samples and key expansion"
            );
        }
    }

    /// Pillow 13.0.0 keeps the first two bytes of an over-long grayscale `tRNS`
    /// chunk as the key; a truncated chunk or a non-gray16 PNG has none.
    #[test]
    fn gray16_transparency_reads_the_leading_key_bytes_like_pillow() {
        fn header(depth: u8, color_type: u8, trns: &[u8]) -> Vec<u8> {
            let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
            png.extend_from_slice(&13_u32.to_be_bytes());
            png.extend_from_slice(b"IHDR");
            png.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1, depth, color_type, 0, 0, 0]);
            png.extend_from_slice(&[0; 4]);
            png.extend_from_slice(&(trns.len() as u32).to_be_bytes());
            png.extend_from_slice(b"tRNS");
            png.extend_from_slice(trns);
            png.extend_from_slice(&[0; 4]);
            png
        }
        assert_eq!(
            png_gray16_transparency(&header(16, 0, &[0, 5, 0, 9])),
            Some(5)
        );
        assert_eq!(png_gray16_transparency(&header(16, 0, &[0])), None);
        assert_eq!(png_gray16_transparency(&header(8, 0, &[0, 5])), None);
        assert_eq!(
            png_gray16_transparency(&header(16, 2, &[0, 5, 0, 5, 0, 5])),
            None
        );
    }

    /// Pillow loads 16-bit RGB/RGBA/LA PNGs as 8-bit modes by keeping each
    /// sample's high byte (values taken from a Pillow 13.0.0 run).
    #[test]
    fn sixteen_bit_color_pngs_reduce_like_pillow_modes() {
        let rgb = png_source(16, 2, &[40_000, 300, 65_535, 1_000, 2_000, 3_000], None);
        let rgba = png_source(
            16,
            6,
            &[40_000, 300, 65_535, 30_000, 1_000, 2_000, 3_000, 65_535],
            None,
        );
        let la = png_source(16, 4, &[40_000, 50_000, 300, 65_535], None);
        let decode = |raw: &[u8]| {
            decode_image_with_pil_source_modes(raw, Some(image::ImageFormat::Png)).unwrap()
        };
        assert_eq!(decode(&rgb).into_rgb8().into_raw(), [156, 1, 255, 3, 7, 11]);
        assert_eq!(
            decode(&rgba).into_rgba8().into_raw(),
            [156, 1, 255, 117, 3, 7, 11, 255]
        );
        let la = decode(&la);
        assert!(matches!(la, image::DynamicImage::ImageRgba8(_)));
        assert_eq!(
            la.into_rgba8().into_raw(),
            [156, 156, 156, 195, 1, 1, 1, 255]
        );

        // The PNG round trip carries the reduced 8-bit modes, not 16-bit.
        let reencoded = reencode_image_with_pil_settings(&rgb, image::ImageFormat::Png).unwrap();
        let reencoded =
            image::load_from_memory_with_format(&reencoded, image::ImageFormat::Png).unwrap();
        assert_eq!(reencoded.color(), image::ColorType::Rgb8);
        assert_eq!(reencoded.into_rgb8().into_raw(), [156, 1, 255, 3, 7, 11]);
    }

    #[test]
    fn png_encoding_preserves_alpha() {
        let rgba = image::DynamicImage::ImageRgba8(image::ImageBuffer::from_pixel(
            2,
            1,
            image::Rgba([10, 20, 30, 64]),
        ));
        let encoded = encode_image_with_pil_settings(&rgba, image::ImageFormat::Png).unwrap();
        let decoded = image::load_from_memory_with_format(&encoded, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded.get_pixel(0, 0).0, [10, 20, 30, 64]);
    }

    #[tokio::test]
    async fn media_fetch_read_idle_timeout_keeps_its_diagnostic() {
        use std::rc::Rc;

        use crate::clock::SimClock;
        use tokio::io::AsyncReadExt;

        tokio::task::LocalSet::new()
            .run_until(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = format!("http://{}/asset.png", listener.local_addr().unwrap());
                let (sent_tx, sent_rx) = tokio::sync::oneshot::channel();
                let peer = tokio::task::spawn_local(async move {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut request = [0_u8; 4096];
                    assert!(stream.read(&mut request).await.unwrap() > 0);
                    sent_tx.send(()).unwrap();
                    std::future::pending::<()>().await;
                });
                let clock = Rc::new(SimClock::new());
                let transport = HttpTransport::new(
                    clock.clone(),
                    crate::transport_http_wire::config::ClientConfig {
                        head_idle_timeout_ns: Some(2),
                        total_timeout_ns: Some(5),
                        ..crate::transport_http_wire::config::ClientConfig::default()
                    },
                );
                let fetch = tokio::task::spawn_local(async move {
                    HttpMediaFetcher::new(&transport).fetch(&url).await
                });
                sent_rx.await.unwrap();
                clock.advance_to(2);
                let error = fetch.await.unwrap().unwrap_err();
                assert!(error.message.contains("failed to download media URL"));
                assert!(
                    error.message.contains("response read idle timeout"),
                    "{error:?}"
                );
                assert!(error.message.contains("--read-idle-timeout-seconds"));
                assert!(!error.message.contains("TimeoutError()"), "{error:?}");
                peer.abort();
                let _ = peer.await;
            })
            .await;
    }

    #[tokio::test]
    async fn media_fetch_timeout_uses_oracle_repr_before_wrapping() {
        use std::rc::Rc;

        use crate::clock::SimClock;
        use tokio::io::AsyncReadExt;

        tokio::task::LocalSet::new()
            .run_until(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = format!("http://{}/asset.png", listener.local_addr().unwrap());
                let (sent_tx, sent_rx) = tokio::sync::oneshot::channel();
                let peer = tokio::task::spawn_local(async move {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut request = [0_u8; 4096];
                    assert!(stream.read(&mut request).await.unwrap() > 0);
                    sent_tx.send(()).unwrap();
                    std::future::pending::<()>().await;
                });
                let clock = Rc::new(SimClock::new());
                let transport = HttpTransport::new(
                    clock.clone(),
                    crate::transport_http_wire::config::ClientConfig {
                        total_timeout_ns: Some(5),
                        ..crate::transport_http_wire::config::ClientConfig::default()
                    },
                );
                let fetch = tokio::task::spawn_local(async move {
                    HttpMediaFetcher::new(&transport).fetch(&url).await
                });
                sent_rx.await.unwrap();
                clock.advance_to(5);
                let error = fetch.await.unwrap().unwrap_err();
                assert!(error.message.contains("TimeoutError()"), "{error:?}");
                assert!(
                    !error.message.contains("request timeout after"),
                    "{error:?}"
                );
                peer.abort();
                let _ = peer.await;
            })
            .await;
    }
}
