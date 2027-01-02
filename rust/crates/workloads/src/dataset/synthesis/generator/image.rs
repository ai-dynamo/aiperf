// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native deterministic image generator.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use aiperf_core::rng::namespace::{
    DATASET_IMAGE_DIMENSIONS, DATASET_IMAGE_FORMAT, DATASET_IMAGE_NOISE, DATASET_IMAGE_SOURCE,
};
use aiperf_core::rng::{
    ConfiguredRandomGenerator, RandomGenerator, RngRoot, RuntimeRandomGenerator,
};
use aiperf_core::transport_http_wire::transport::inline_media::{
    decode_image_with_pil_source_modes, encode_image_with_pil_settings, encode_keyed_gray16_png,
    gray16_rgb_for_jpeg, png_gray16_transparency,
};
use bytes::Bytes;
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, Rgb};
use tiff::decoder::{Decoder as TiffDecoder, DecodingResult as TiffDecodingResult};

use super::{
    GeneratedMedia, SourceImageSampling, SyntheticImageConfig, SyntheticImageFormat,
    SyntheticImageSource, SyntheticMediaGenerator,
};
use crate::dataset::error::{DatasetError, Result};
#[cfg(any(test, feature = "test-util"))]
use crate::dataset::media::synthetic::InlineSyntheticMediaPublisher;
use crate::dataset::media::synthetic::{SyntheticMediaFormat, SyntheticMediaPublisher};
use crate::dataset::media::{MAX_MEDIA_BODY_BYTES, read_local_media};
use aiperf_core::segment_store::segment::MediaKind;

static BUNDLED_IMAGES: &[&[u8]] = &[
    include_bytes!(
        "../../../../assets/dataset_synthesis/source_images/0bfd8fdf-457f-43c8-9253-a2346d37d26a_1024.jpg"
    ),
    include_bytes!(
        "../../../../assets/dataset_synthesis/source_images/119544eb-9bbf-47d1-8d93-a51de6370295_861.jpg"
    ),
    include_bytes!(
        "../../../../assets/dataset_synthesis/source_images/1ba066e0-7291-4ef4-8a6e-e8724af7f046_865.jpg"
    ),
    include_bytes!(
        "../../../../assets/dataset_synthesis/source_images/c946f826-4a9a-4ca2-b891-9f791d38092b_1024.jpg"
    ),
];

#[derive(Debug, Clone)]
enum SourceImage {
    Bundled(usize),
    Path(PathBuf),
}

#[derive(Debug)]
enum DecodedSourceImage {
    Dynamic(DynamicImage),
    /// 16-bit grayscale PNG with a `tRNS` key: Pillow's `I;16` with
    /// `info["transparency"]`, which survives its resize and PNG save.
    KeyedGray16 {
        image: ImageBuffer<Luma<u16>, Vec<u16>>,
        transparency: u16,
    },
    GrayI32(ImageBuffer<Luma<i32>, Vec<i32>>),
    GrayU32(ImageBuffer<Luma<u32>, Vec<u32>>),
}

impl DecodedSourceImage {
    fn resize_exact(&self, width: u32, height: u32) -> Self {
        match self {
            Self::Dynamic(image) => {
                Self::Dynamic(image.resize_exact(width, height, FilterType::Lanczos3))
            }
            Self::KeyedGray16 {
                image,
                transparency,
            } => Self::KeyedGray16 {
                image: image::imageops::resize(image, width, height, FilterType::Lanczos3),
                transparency: *transparency,
            },
            Self::GrayI32(image) => Self::GrayI32(resize_integer_gray(image, width, height)),
            Self::GrayU32(image) => Self::GrayU32(resize_integer_gray(image, width, height)),
        }
    }
}

trait Gray32Sample: image::Primitive {
    fn to_resample(self) -> f64;
    fn from_resampled(value: f64) -> Self;
}

impl Gray32Sample for i32 {
    fn to_resample(self) -> f64 {
        self as f64
    }

    fn from_resampled(value: f64) -> Self {
        value.round() as i32
    }
}

impl Gray32Sample for u32 {
    fn to_resample(self) -> f64 {
        self as f64
    }

    fn from_resampled(value: f64) -> Self {
        value.round() as u32
    }
}

fn lanczos3_weight(value: f64) -> f64 {
    fn sinc(value: f64) -> f64 {
        if value == 0.0 {
            1.0
        } else {
            let scaled = value * std::f64::consts::PI;
            scaled.sin() / scaled
        }
    }

    if value.abs() < 3.0 {
        sinc(value) * sinc(value / 3.0)
    } else {
        0.0
    }
}

/// Match image's Lanczos3 coordinate and antialiasing rules, retaining one
/// channel in f64 so every i32/u32 endpoint survives the round trip.
fn integer_lanczos_weights(source_len: u32, target_len: u32, target_index: u32) -> Vec<(u32, f64)> {
    let ratio = f64::from(source_len) / f64::from(target_len);
    let scale = ratio.max(1.0);
    let support = 3.0 * scale;
    let center = (f64::from(target_index) + 0.5) * ratio;
    let left = ((center - support).floor() as i64).clamp(0, i64::from(source_len) - 1) as u32;
    let right =
        ((center + support).ceil() as i64).clamp(i64::from(left) + 1, i64::from(source_len)) as u32;
    let center = center - 0.5;
    let mut weights = (left..right)
        .map(|index| {
            let weight = lanczos3_weight((f64::from(index) - center) / scale);
            (index, weight)
        })
        .collect::<Vec<_>>();
    let sum = weights.iter().map(|(_, weight)| weight).sum::<f64>();
    for (_, weight) in &mut weights {
        *weight /= sum;
    }
    weights
}

/// The image crate's resizer converts channels through f32 and pads missing
/// alpha with DEFAULT_MAX_VALUE. Either conversion can panic for valid Gray32
/// endpoints. Resample the single channel directly in f64; Rust's rounded
/// float-to-integer casts saturate at the concrete i32/u32 domain boundaries.
fn resize_integer_gray<T>(
    image: &ImageBuffer<Luma<T>, Vec<T>>,
    width: u32,
    height: u32,
) -> ImageBuffer<Luma<T>, Vec<T>>
where
    T: Gray32Sample,
{
    if image.dimensions() == (width, height) {
        return image.clone();
    }
    if image.width() == 0 || image.height() == 0 || width == 0 || height == 0 {
        return ImageBuffer::from_fn(width, height, |_, _| Luma([T::zero()]));
    }

    let vertical_weights = (0..height)
        .map(|index| integer_lanczos_weights(image.height(), height, index))
        .collect::<Vec<_>>();
    let vertical = ImageBuffer::from_fn(image.width(), height, |x, y| {
        let value = vertical_weights[y as usize]
            .iter()
            .map(|(source_y, weight)| image.get_pixel(x, *source_y).0[0].to_resample() * weight)
            .sum::<f64>();
        Luma([value])
    });
    let horizontal_weights = (0..width)
        .map(|index| integer_lanczos_weights(image.width(), width, index))
        .collect::<Vec<_>>();
    ImageBuffer::from_fn(width, height, |x, y| {
        let value = horizontal_weights[x as usize]
            .iter()
            .map(|(source_x, weight)| vertical.get_pixel(*source_x, y).0[0] * weight)
            .sum::<f64>();
        Luma([T::from_resampled(value)])
    })
}

/// Rust-native synthetic image generator.
pub struct NativeImageGenerator {
    config: SyntheticImageConfig,
    dimensions_rng: ConfiguredRandomGenerator,
    format_rng: ConfiguredRandomGenerator,
    source_rng: ConfiguredRandomGenerator,
    noise_rng: ConfiguredRandomGenerator,
    sources: Vec<SourceImage>,
    available: Vec<usize>,
    shuffle_cycle: Vec<usize>,
    sequential_index: usize,
    /// Retained noise pixel buffer: zeroed only when it grows (the fill
    /// overwrites the logical prefix regardless), so steady-state noise
    /// generation allocates nothing for pixels.
    noise_scratch: Vec<u8>,
    publisher: Arc<dyn SyntheticMediaPublisher>,
}

impl NativeImageGenerator {
    /// Validate configuration and index finite image sources without decoding them.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(config: SyntheticImageConfig, root: RngRoot) -> Result<Self> {
        Self::new_with_publisher(config, root, Arc::new(InlineSyntheticMediaPublisher))
    }

    /// Validate configuration and bind an injected final publication policy.
    pub fn new_with_publisher(
        config: SyntheticImageConfig,
        root: RngRoot,
        publisher: Arc<dyn SyntheticMediaPublisher>,
    ) -> Result<Self> {
        if config.batch_size == 0 {
            return Err(DatasetError::Validation(
                "an image generator requires batch_size > 0".into(),
            ));
        }
        if matches!(config.source, SyntheticImageSource::Noise)
            && config.source_sampling != SourceImageSampling::RandomWithReplacement
        {
            return Err(DatasetError::Validation(
                "noise images require random-with-replacement source sampling".into(),
            ));
        }
        let sources = match &config.source {
            SyntheticImageSource::Noise => Vec::new(),
            SyntheticImageSource::BundledAssets => (0..BUNDLED_IMAGES.len())
                .map(SourceImage::Bundled)
                .collect(),
            SyntheticImageSource::Directory(path) => index_directory(path)?,
        };
        let available = (0..sources.len()).collect();
        Ok(Self {
            config,
            dimensions_rng: root.derive_generator(DATASET_IMAGE_DIMENSIONS),
            format_rng: root.derive_generator(DATASET_IMAGE_FORMAT),
            source_rng: root.derive_generator(DATASET_IMAGE_SOURCE),
            noise_rng: root.derive_generator(DATASET_IMAGE_NOISE),
            sources,
            available,
            shuffle_cycle: Vec::new(),
            sequential_index: 0,
            noise_scratch: Vec::new(),
            publisher,
        })
    }

    fn dimensions(&mut self) -> Result<(u32, u32)> {
        let width = self
            .config
            .width
            .sample_int(&mut self.dimensions_rng)
            .map_err(|error| DatasetError::Validation(error.to_string()))?;
        let height = self
            .config
            .height
            .sample_int(&mut self.dimensions_rng)
            .map_err(|error| DatasetError::Validation(error.to_string()))?;
        let width = u32::try_from(width).map_err(|_| {
            DatasetError::Validation(format!("sampled image width {width} exceeds u32"))
        })?;
        let height = u32::try_from(height).map_err(|_| {
            DatasetError::Validation(format!("sampled image height {height} exceeds u32"))
        })?;
        width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| DatasetError::Validation("sampled image dimensions overflow".into()))?;
        Ok((width, height))
    }

    /// Decode and resize a bundled/directory source image. Noise sources are
    /// served by `generate_noise` instead; this path always has `sources`.
    fn source_image(&mut self, width: u32, height: u32) -> Result<DecodedSourceImage> {
        while !self.available.is_empty() {
            let index = self.next_source_index()?;
            let decoded = match &self.sources[index] {
                SourceImage::Bundled(index) => {
                    decode_image_with_pil_source_modes(BUNDLED_IMAGES[*index], None)
                        .map(DecodedSourceImage::Dynamic)
                }
                SourceImage::Path(path) => decode_source_path(path),
            };
            match decoded {
                Ok(image) => {
                    return Ok(image.resize_exact(width, height));
                }
                Err(_) => self.retire(index),
            }
        }
        Err(DatasetError::Validation(
            "no readable source images remain".into(),
        ))
    }

    fn next_source_index(&mut self) -> Result<usize> {
        match self.config.source_sampling {
            SourceImageSampling::RandomWithReplacement => self
                .source_rng
                .choice(&self.available)
                .copied()
                .map_err(|error| DatasetError::Validation(error.to_string())),
            SourceImageSampling::ShuffleCycle => {
                if self.shuffle_cycle.is_empty() {
                    self.shuffle_cycle.clone_from(&self.available);
                    self.source_rng.shuffle(&mut self.shuffle_cycle);
                }
                self.shuffle_cycle.pop().ok_or_else(|| {
                    DatasetError::Validation("no readable source images remain".into())
                })
            }
            SourceImageSampling::SequentialCycle => {
                for _ in 0..self.sources.len() {
                    let index = self.sequential_index;
                    self.sequential_index = (self.sequential_index + 1) % self.sources.len();
                    if self.available.contains(&index) {
                        return Ok(index);
                    }
                }
                Err(DatasetError::Validation(
                    "no readable source images remain".into(),
                ))
            }
        }
    }

    fn retire(&mut self, index: usize) {
        self.available.retain(|candidate| *candidate != index);
        self.shuffle_cycle.retain(|candidate| *candidate != index);
    }

    fn output_format(&mut self) -> Result<ImageFormat> {
        match self.config.format {
            SyntheticImageFormat::Png => Ok(ImageFormat::Png),
            SyntheticImageFormat::Jpeg => Ok(ImageFormat::Jpeg),
            SyntheticImageFormat::Random => self
                .format_rng
                .choice(&[ImageFormat::Png, ImageFormat::Jpeg])
                .copied()
                .map_err(|error| DatasetError::Validation(error.to_string())),
        }
    }

    /// Fill the retained scratch buffer and encode. Noise PNG uses stored
    /// DEFLATE blocks because its parity contract pins decoded pixels, not
    /// encoder bytes; noise JPEG shares the oracle's quality-85 settings.
    fn generate_noise(&mut self, width: u32, height: u32) -> Result<Option<GeneratedMedia>> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| DatasetError::Validation("image allocation overflow".into()))?;
        if self.noise_scratch.len() < len {
            self.noise_scratch.resize(len, 0);
        }
        self.noise_rng.fill_bytes(&mut self.noise_scratch[..len]);
        let format = self.output_format()?;
        if format == ImageFormat::Png
            && let Some(png) = encode_noise_png_stored(&self.noise_scratch[..len], width, height)
        {
            return Ok(Some(GeneratedMedia {
                kind: MediaKind::Image,
                wire: self
                    .publisher
                    .publish(SyntheticMediaFormat::ImagePng, Bytes::from(png))?,
                duration_seconds: None,
            }));
        }
        let mut pixels = std::mem::take(&mut self.noise_scratch);
        pixels.truncate(len);
        let image = DynamicImage::ImageRgb8(
            ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, pixels)
                .ok_or_else(|| DatasetError::Validation("invalid RGB image geometry".into()))?,
        );
        let encoded = encode_noise_with_format(&image, format);
        // An `ImageRgb8` converts to RGB by moving its buffer, not copying it.
        self.noise_scratch = image.into_rgb8().into_raw();
        let media_format = match format {
            ImageFormat::Png => SyntheticMediaFormat::ImagePng,
            ImageFormat::Jpeg => SyntheticMediaFormat::ImageJpeg,
            other => {
                return Err(DatasetError::Validation(format!(
                    "image encoding failed: unsupported output format {other:?}"
                )));
            }
        };
        Ok(Some(GeneratedMedia {
            kind: MediaKind::Image,
            wire: self
                .publisher
                .publish(media_format, Bytes::from(encoded?))?,
            duration_seconds: None,
        }))
    }
}

impl SyntheticMediaGenerator for NativeImageGenerator {
    fn generate(&mut self) -> Result<Option<GeneratedMedia>> {
        let (width, height) = self.dimensions()?;
        if matches!(self.config.source, SyntheticImageSource::Noise) {
            return self.generate_noise(width, height);
        }
        let image = self.source_image(width, height)?;
        let format = self.output_format()?;
        let media_format = match format {
            ImageFormat::Png => SyntheticMediaFormat::ImagePng,
            ImageFormat::Jpeg => SyntheticMediaFormat::ImageJpeg,
            other => {
                return Err(DatasetError::Validation(format!(
                    "image encoding failed: unsupported output format {other:?}"
                )));
            }
        };
        Ok(Some(GeneratedMedia {
            kind: MediaKind::Image,
            wire: self.publisher.publish(
                media_format,
                Bytes::from(encode_source_with_pil_settings(&image, format)?),
            )?,
            duration_seconds: None,
        }))
    }
}

/// Pillow registers `.jpe` as a JPEG alias that the `image` crate does not.
fn source_image_format(path: &Path) -> image::ImageResult<ImageFormat> {
    if path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("jpe"))
    {
        Ok(ImageFormat::Jpeg)
    } else {
        ImageFormat::from_path(path)
    }
}

/// Acquire one directory source image's bytes once, then decode only those.
///
/// The read follows symlinks but admits only a regular file within the media
/// body bound, so a FIFO, device or oversized entry indexed by its extension is
/// refused (and retired by the caller) without blocking or exhausting memory.
/// Both decoders consume the acquired buffer; the path is never reopened.
fn decode_source_path(path: &Path) -> image::ImageResult<DecodedSourceImage> {
    let format = source_image_format(path)?;
    let bytes = read_local_media(path, MAX_MEDIA_BODY_BYTES)?;
    decode_source_bytes(&bytes, format)
}

/// Decode an acquired source image, falling back to the 32-bit integer TIFF
/// decoder on the same bytes when the `image` codec refuses them.
fn decode_source_bytes(
    bytes: &[u8],
    format: ImageFormat,
) -> image::ImageResult<DecodedSourceImage> {
    match decode_image_with_pil_source_modes(bytes, Some(format)) {
        Ok(image) => Ok(match (image, png_gray16_transparency(bytes)) {
            (DynamicImage::ImageLuma16(image), Some(transparency)) => {
                DecodedSourceImage::KeyedGray16 {
                    image,
                    transparency,
                }
            }
            (image, _) => DecodedSourceImage::Dynamic(image),
        }),
        Err(original_error) => match decode_integer_tiff(bytes) {
            Ok(image) => Ok(image),
            Err(_) => Err(original_error),
        },
    }
}

/// The `image` TIFF adapter rejects integer samples wider than 16 bits. Decode
/// that grayscale case directly so mode-I values survive until output conversion.
fn decode_integer_tiff(bytes: &[u8]) -> image::ImageResult<DecodedSourceImage> {
    let mut decoder = TiffDecoder::new(Cursor::new(bytes)).map_err(tiff_decoding_error)?;
    let (width, height) = decoder.dimensions().map_err(tiff_decoding_error)?;
    if decoder.colortype().map_err(tiff_decoding_error)? != tiff::ColorType::Gray(32) {
        return Err(invalid_integer_tiff("TIFF is not 32-bit integer grayscale"));
    }
    match decoder.read_image().map_err(tiff_decoding_error)? {
        TiffDecodingResult::I32(samples) => ImageBuffer::from_raw(width, height, samples)
            .map(DecodedSourceImage::GrayI32)
            .ok_or_else(|| invalid_integer_tiff("signed TIFF sample count mismatch")),
        TiffDecodingResult::U32(samples) => ImageBuffer::from_raw(width, height, samples)
            .map(DecodedSourceImage::GrayU32)
            .ok_or_else(|| invalid_integer_tiff("unsigned TIFF sample count mismatch")),
        _ => Err(invalid_integer_tiff(
            "TIFF did not decode as 32-bit integer grayscale",
        )),
    }
}

fn tiff_decoding_error(error: tiff::TiffError) -> image::ImageError {
    image::ImageError::Decoding(image::error::DecodingError::new(
        ImageFormat::Tiff.into(),
        error,
    ))
}

fn invalid_integer_tiff(message: &'static str) -> image::ImageError {
    image::ImageError::Decoding(image::error::DecodingError::new(
        ImageFormat::Tiff.into(),
        message,
    ))
}

fn index_directory(path: &Path) -> Result<Vec<SourceImage>> {
    if !path.exists() {
        return Err(DatasetError::Validation(format!(
            "image source directory {} does not exist",
            path.display()
        )));
    }
    if !path.is_dir() {
        return Err(DatasetError::Validation(format!(
            "image source {} is not a directory",
            path.display()
        )));
    }
    let mut paths = fs::read_dir(path)?
        .map(|entry| entry.map_err(DatasetError::from))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        // Python glob's `*` excludes leading-dot basenames by default.
        .filter(|entry| !entry.file_name().as_encoded_bytes().starts_with(b"."))
        .map(|entry| entry.path())
        .filter(|path| source_image_format(path).is_ok())
        .collect::<Vec<_>>();
    paths.sort();
    if paths.is_empty() {
        return Err(DatasetError::Validation(format!(
            "no supported source images found in {}",
            path.display()
        )));
    }
    Ok(paths.into_iter().map(SourceImage::Path).collect())
}

fn encode_source_with_pil_settings(
    image: &DecodedSourceImage,
    format: ImageFormat,
) -> Result<Vec<u8>> {
    match image {
        DecodedSourceImage::Dynamic(image) => encode_with_pil_settings(image, format),
        DecodedSourceImage::KeyedGray16 {
            image,
            transparency,
        } => match format {
            ImageFormat::Png => encode_keyed_gray16_png(image, *transparency).map_err(|error| {
                DatasetError::Validation(format!("image encoding failed: {error}"))
            }),
            // Convert from the borrowed raster rather than cloning it into a
            // `DynamicImage` only to convert it again.
            ImageFormat::Jpeg => encode_with_pil_settings(
                &DynamicImage::ImageRgb8(gray16_rgb_for_jpeg(image)),
                format,
            ),
            other => Err(DatasetError::Validation(format!(
                "image encoding failed: unsupported output format {other:?}"
            ))),
        },
        DecodedSourceImage::GrayI32(image) => encode_integer_gray(image, format),
        DecodedSourceImage::GrayU32(image) => encode_integer_gray(image, format),
    }
}

/// Mode-I PNG conversion clips only after resizing. JPEG uses Pillow's direct
/// integer-to-RGB saturation instead of a 16-bit grayscale intermediate.
fn encode_integer_gray<T>(
    image: &ImageBuffer<Luma<T>, Vec<T>>,
    format: ImageFormat,
) -> Result<Vec<u8>>
where
    T: image::Primitive + Into<i64>,
{
    let converted = match format {
        ImageFormat::Png => DynamicImage::ImageLuma16(ImageBuffer::from_fn(
            image.width(),
            image.height(),
            |x, y| {
                let value = image.get_pixel(x, y).0[0].into();
                Luma([value.clamp(0, i64::from(u16::MAX)) as u16])
            },
        )),
        ImageFormat::Jpeg => DynamicImage::ImageRgb8(ImageBuffer::from_fn(
            image.width(),
            image.height(),
            |x, y| {
                let value = image.get_pixel(x, y).0[0].into();
                let value = value.clamp(0, i64::from(u8::MAX)) as u8;
                Rgb([value; 3])
            },
        )),
        other => {
            return Err(DatasetError::Validation(format!(
                "image encoding failed: unsupported output format {other:?}"
            )));
        }
    };
    encode_with_pil_settings(&converted, format)
}

fn encode_with_pil_settings(image: &DynamicImage, format: ImageFormat) -> Result<Vec<u8>> {
    encode_image_with_pil_settings(image, format)
        .map_err(|error| DatasetError::Validation(format!("image encoding failed: {error}")))
}

/// Noise PNG geometry too large for a single stored IDAT chunk (the stored
/// fast path runs earlier) falls back to the uncompressed/no-filter
/// `PngEncoder`; noise JPEG uses the shared oracle settings.
fn encode_noise_with_format(image: &DynamicImage, format: ImageFormat) -> Result<Vec<u8>> {
    if format != ImageFormat::Png {
        return encode_with_pil_settings(image, format);
    }
    let mut encoded = Cursor::new(Vec::new());
    image
        .write_with_encoder(PngEncoder::new_with_quality(
            &mut encoded,
            CompressionType::Uncompressed,
            PngFilterType::NoFilter,
        ))
        .map_err(|error| DatasetError::Validation(format!("image encoding failed: {error}")))?;
    Ok(encoded.into_inner())
}

/// Encode raw RGB pixels as a PNG whose single IDAT chunk holds a zlib stream
/// of stored (uncompressed) DEFLATE blocks with filter type 0 on every row:
/// the cheapest valid PNG container for incompressible noise. Returns `None`
/// for degenerate dimensions (zero-sized, which the image-crate path rejects
/// as before) or when the filtered stream cannot fit one IDAT chunk's u32
/// length.
fn encode_noise_png_stored(pixels: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    if width == 0 || height == 0 {
        return None;
    }
    let row_len = width as usize * 3;
    let filtered_len = (row_len + 1).checked_mul(height as usize)?;
    let block_count = filtered_len.div_ceil(65_535);
    let idat_len = filtered_len
        .checked_add(2)?
        .checked_add(block_count.checked_mul(5)?)?
        .checked_add(4)?;
    let idat_len = u32::try_from(idat_len).ok()?;
    debug_assert_eq!(pixels.len(), row_len * height as usize);
    let mut out = Vec::with_capacity(8 + 25 + 12 + idat_len as usize + 12);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    // IHDR: 8-bit truecolor RGB, no interlace.
    out.extend_from_slice(&13u32.to_be_bytes());
    let ihdr_start = out.len();
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&[8, 2, 0, 0, 0]);
    let crc = crc32fast::hash(&out[ihdr_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    // IDAT
    out.extend_from_slice(&idat_len.to_be_bytes());
    let idat_start = out.len();
    out.extend_from_slice(b"IDAT");
    {
        let mut writer = StoredZlibWriter::new(&mut out, filtered_len);
        for row in pixels.chunks_exact(row_len) {
            writer.write(&[0]); // filter type 0 (None)
            writer.write(row);
        }
        writer.finish();
    }
    let crc = crc32fast::hash(&out[idat_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    // IEND
    out.extend_from_slice(&0u32.to_be_bytes());
    let iend_start = out.len();
    out.extend_from_slice(b"IEND");
    let crc = crc32fast::hash(&out[iend_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    Some(out)
}

/// Streaming writer appending a zlib stream of stored DEFLATE blocks (at most
/// 65,535 bytes each) to `out`, computing the zlib adler32 checksum over the
/// uncompressed bytes as they pass through.
struct StoredZlibWriter<'a> {
    out: &'a mut Vec<u8>,
    remaining_in_block: usize,
    adler: simd_adler32::Adler32,
    filtered_total: usize,
    filtered_written: usize,
}

impl<'a> StoredZlibWriter<'a> {
    fn new(out: &'a mut Vec<u8>, filtered_total: usize) -> StoredZlibWriter<'a> {
        debug_assert!(filtered_total > 0, "stored PNG requires a pixel stream");
        // zlib header: CMF 0x78 (deflate, 32 KiB window), FLG 0x01 (valid
        // check bits, no preset dictionary, fastest level).
        out.extend_from_slice(&[0x78, 0x01]);
        StoredZlibWriter {
            out,
            remaining_in_block: 0,
            adler: simd_adler32::Adler32::new(),
            filtered_total,
            filtered_written: 0,
        }
    }

    fn write(&mut self, mut data: &[u8]) {
        self.adler.write(data);
        self.filtered_written += data.len();
        while !data.is_empty() {
            if self.remaining_in_block == 0 {
                let remaining = self.filtered_total - (self.filtered_written - data.len());
                let block_len = remaining.min(65_535);
                // BFINAL set on the last block; BTYPE 00 (stored), then the
                // little-endian length and its one's complement.
                self.out.push(u8::from(block_len == remaining));
                self.out
                    .extend_from_slice(&(block_len as u16).to_le_bytes());
                self.out
                    .extend_from_slice(&(!(block_len as u16)).to_le_bytes());
                self.remaining_in_block = block_len;
            }
            let take = self.remaining_in_block.min(data.len());
            self.out.extend_from_slice(&data[..take]);
            self.remaining_in_block -= take;
            data = &data[take..];
        }
    }

    fn finish(self) {
        debug_assert_eq!(self.filtered_written, self.filtered_total);
        self.out
            .extend_from_slice(&self.adler.finish().to_be_bytes());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    use super::*;

    #[derive(Debug, Default)]
    struct RecordingPublisher {
        published: Mutex<Vec<(SyntheticMediaFormat, Bytes)>>,
    }

    impl SyntheticMediaPublisher for RecordingPublisher {
        fn publish(
            &self,
            format: SyntheticMediaFormat,
            encoded: Bytes,
        ) -> crate::dataset::media::MediaPublishResult<Bytes> {
            self.published.lock().unwrap().push((format, encoded));
            Ok(Bytes::from_static(b"http://content/image.png"))
        }
    }

    #[test]
    fn noise_image_has_sampled_geometry_and_valid_data_uri() {
        let config = SyntheticImageConfig {
            batch_size: 1,
            width: aiperf_core::rng::SamplingDistribution::fixed(7.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(5.0).unwrap(),
            format: SyntheticImageFormat::Png,
            ..SyntheticImageConfig::default()
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(9))).unwrap();
        let generated = generator.generate().unwrap().unwrap();
        let encoded = generated.wire.split(|byte| *byte == b',').nth(1).unwrap();
        let decoded = STANDARD.decode(encoded).unwrap();
        let image = image::load_from_memory_with_format(&decoded, ImageFormat::Png).unwrap();
        assert_eq!((image.width(), image.height()), (7, 5));
    }

    #[test]
    fn noise_png_retains_stored_deflate_fast_path() {
        let config = SyntheticImageConfig {
            batch_size: 1,
            width: aiperf_core::rng::SamplingDistribution::fixed(7.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(5.0).unwrap(),
            format: SyntheticImageFormat::Png,
            ..SyntheticImageConfig::default()
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(9))).unwrap();
        let generated = generator.generate().unwrap().unwrap();
        let payload = STANDARD
            .decode(
                generated
                    .wire
                    .strip_prefix(b"data:image/png;base64,")
                    .unwrap(),
            )
            .unwrap();
        let idat = payload
            .windows(4)
            .position(|chunk| chunk == b"IDAT")
            .expect("missing PNG IDAT");
        assert_eq!(payload.get(idat + 4..idat + 6), Some(&[0x78, 0x01][..]));
    }

    #[test]
    fn noise_jpeg_uses_pil_quality_and_subsampling() {
        let config = SyntheticImageConfig {
            batch_size: 1,
            width: aiperf_core::rng::SamplingDistribution::fixed(7.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(5.0).unwrap(),
            format: SyntheticImageFormat::Jpeg,
            ..SyntheticImageConfig::default()
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(9))).unwrap();
        let generated = generator.generate().unwrap().unwrap();
        let payload = STANDARD
            .decode(
                generated
                    .wire
                    .strip_prefix(b"data:image/jpeg;base64,")
                    .unwrap(),
            )
            .unwrap();
        aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
    }

    #[test]
    fn noise_png_preserves_rgb_draws_across_images() {
        for (width, height) in [(1, 1), (7, 5), (512, 512)] {
            let root = RngRoot::new(Some(9));
            let config = SyntheticImageConfig {
                batch_size: 1,
                width: aiperf_core::rng::SamplingDistribution::fixed(f64::from(width)).unwrap(),
                height: aiperf_core::rng::SamplingDistribution::fixed(f64::from(height)).unwrap(),
                format: SyntheticImageFormat::Png,
                ..SyntheticImageConfig::default()
            };
            let mut generator = NativeImageGenerator::new(config, root).unwrap();
            let mut noise_rng: ConfiguredRandomGenerator =
                root.derive_generator("dataset.image.noise");
            for _ in 0..3 {
                let mut expected = vec![0; (width * height * 3) as usize];
                noise_rng.fill_bytes(&mut expected);
                let generated = generator.generate().unwrap().unwrap();
                let png = STANDARD
                    .decode(
                        generated
                            .wire
                            .strip_prefix(b"data:image/png;base64,")
                            .unwrap(),
                    )
                    .unwrap();
                let decoded = image::load_from_memory_with_format(&png, ImageFormat::Png)
                    .unwrap()
                    .to_rgb8();
                assert_eq!(decoded.dimensions(), (width, height));
                assert_eq!(decoded.as_raw(), &expected);
            }
        }
    }

    #[test]
    fn noise_png_round_trips_across_stored_block_boundaries() {
        // Geometries chosen so the filtered stream (one filter byte plus one
        // row per image row) lands on, straddles, and far exceeds the
        // 65,535-byte stored-block limit: 1x70000 crosses many boundaries one
        // byte at a time, 30000x3 has rows larger than a whole block, 255x86
        // overflows the first block by 341 bytes, 512x512 is the perf-matrix
        // shape, and 1x1 / 7x5 cover the tiny end. Decoding through the image
        // crate also validates every chunk CRC and the zlib adler32.
        for (width, height) in [
            (1u32, 70_000u32),
            (30_000, 3),
            (255, 86),
            (512, 512),
            (1, 1),
            (7, 5),
        ] {
            let config = SyntheticImageConfig {
                batch_size: 1,
                width: aiperf_core::rng::SamplingDistribution::fixed(f64::from(width)).unwrap(),
                height: aiperf_core::rng::SamplingDistribution::fixed(f64::from(height)).unwrap(),
                format: SyntheticImageFormat::Png,
                ..SyntheticImageConfig::default()
            };
            let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(9))).unwrap();
            let generated = generator.generate().unwrap().unwrap();
            let png = STANDARD
                .decode(
                    generated
                        .wire
                        .strip_prefix(b"data:image/png;base64,")
                        .unwrap(),
                )
                .unwrap();
            let decoded = image::load_from_memory_with_format(&png, ImageFormat::Png)
                .unwrap()
                .to_rgb8();
            assert_eq!(decoded.dimensions(), (width, height));
            let mut expected = vec![0; (width * height * 3) as usize];
            let mut noise_rng: ConfiguredRandomGenerator =
                RngRoot::new(Some(9)).derive_generator("dataset.image.noise");
            noise_rng.fill_bytes(&mut expected);
            assert_eq!(decoded.as_raw(), &expected, "{width}x{height}");
        }
    }

    #[test]
    fn stored_png_declines_degenerate_geometry() {
        // Zero-sized geometry is unreachable through config (dimension
        // sampling clamps to >= 1); the fast path declines it outright so any
        // direct caller falls back to the shared encoder's outcome.
        assert!(encode_noise_png_stored(&[], 0, 5).is_none());
        assert!(encode_noise_png_stored(&[], 5, 0).is_none());
        // A 1x1 stream is encodable and round-trips through the decoder,
        // which also validates the CRCs and adler32.
        let png = encode_noise_png_stored(&[1, 2, 3], 1, 1).unwrap();
        let decoded = image::load_from_memory_with_format(&png, ImageFormat::Png)
            .unwrap()
            .to_rgb8();
        assert_eq!(decoded.as_raw(), &[1, 2, 3]);
    }

    #[test]
    fn injected_publisher_receives_encoded_image_before_wire_representation() {
        let publisher = Arc::new(RecordingPublisher::default());
        let config = SyntheticImageConfig {
            batch_size: 1,
            width: aiperf_core::rng::SamplingDistribution::fixed(3.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(2.0).unwrap(),
            format: SyntheticImageFormat::Png,
            ..SyntheticImageConfig::default()
        };
        let mut generator = NativeImageGenerator::new_with_publisher(
            config,
            RngRoot::new(Some(9)),
            publisher.clone(),
        )
        .unwrap();

        let generated = generator.generate().unwrap().unwrap();

        assert_eq!(generated.wire, "http://content/image.png");
        let published = publisher.published.lock().unwrap();
        assert_eq!(published[0].0, SyntheticMediaFormat::ImagePng);
        let decoded =
            image::load_from_memory_with_format(&published[0].1, ImageFormat::Png).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (3, 2));
    }

    #[test]
    fn bundled_assets_are_lazy_and_cycle() {
        let config = SyntheticImageConfig {
            batch_size: 1,
            width: aiperf_core::rng::SamplingDistribution::fixed(8.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(6.0).unwrap(),
            format: SyntheticImageFormat::Jpeg,
            source: SyntheticImageSource::BundledAssets,
            source_sampling: SourceImageSampling::SequentialCycle,
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(1))).unwrap();
        for _ in 0..BUNDLED_IMAGES.len() + 1 {
            assert!(
                generator
                    .generate()
                    .unwrap()
                    .unwrap()
                    .wire
                    .starts_with(b"data:image/jpeg;base64,")
            );
        }
    }

    fn solid_color_image(color: [u8; 3], format: ImageFormat) -> Vec<u8> {
        let buffer = ImageBuffer::<Rgb<u8>, _>::from_pixel(4, 4, Rgb(color));
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(buffer)
            .write_to(&mut encoded, format)
            .unwrap();
        encoded.into_inner()
    }

    /// A directory of tiny solid-color PNGs whose decoded color identifies the
    /// selected source index, plus hidden files that the oracle never indexes.
    fn solid_color_source_dir(colors: &[[u8; 3]]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (index, color) in colors.iter().enumerate() {
            fs::write(
                dir.path().join(format!("source_{index}.png")),
                solid_color_image(*color, ImageFormat::Png),
            )
            .unwrap();
        }
        fs::write(
            dir.path().join(".hidden.png"),
            solid_color_image(colors[0], ImageFormat::Png),
        )
        .unwrap();
        fs::write(dir.path().join("._x.png"), b"not an image").unwrap();
        fs::write(
            dir.path().join(".jpe"),
            solid_color_image(colors[0], ImageFormat::Jpeg),
        )
        .unwrap();
        dir
    }

    fn directory_config(dir: &Path, sampling: SourceImageSampling) -> SyntheticImageConfig {
        SyntheticImageConfig {
            batch_size: 1,
            width: aiperf_core::rng::SamplingDistribution::fixed(4.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(4.0).unwrap(),
            format: SyntheticImageFormat::Png,
            source: SyntheticImageSource::Directory(dir.to_path_buf()),
            source_sampling: sampling,
        }
    }

    /// Decode a generated PNG data URI to the solid color of its source image.
    /// Source and target geometry are both 4x4 and the encoding is lossless,
    /// so the decoded pixels are exactly the source pixels.
    fn generated_color(generated: &GeneratedMedia) -> [u8; 3] {
        let encoded = generated
            .wire
            .strip_prefix(b"data:image/png;base64,")
            .expect("png data uri");
        let raw = STANDARD.decode(encoded).unwrap();
        let decoded = image::load_from_memory_with_format(&raw, ImageFormat::Png)
            .unwrap()
            .to_rgb8();
        let first = decoded.get_pixel(0, 0).0;
        assert!(
            decoded.pixels().all(|pixel| pixel.0 == first),
            "solid source stays solid after a same-size lossless round trip"
        );
        first
    }

    const SOURCE_COLORS: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]];

    /// Extract the `DatasetError::Validation` message from a construction or
    /// generation failure; the success payloads are not `Debug`, so
    /// `unwrap_err` is unavailable.
    fn validation_message<T>(result: Result<T>) -> String {
        match result {
            Err(DatasetError::Validation(message)) => message,
            Err(other) => panic!("expected a validation error, got {other}"),
            Ok(_) => panic!("expected a validation error, got Ok"),
        }
    }

    fn generated_indexes(generator: &mut NativeImageGenerator, count: usize) -> Vec<usize> {
        (0..count)
            .map(|_| {
                let color = generated_color(&generator.generate().unwrap().unwrap());
                SOURCE_COLORS
                    .iter()
                    .position(|candidate| *candidate == color)
                    .unwrap_or_else(|| panic!("generated color {color:?} is not a source"))
            })
            .collect()
    }

    /// Oracle parity for finite-source selection: the draw sequence must equal
    /// what the oracle's `_next_source_image_path` produces from
    /// `rng.derive("dataset.image.source")` at
    /// the pinned oracle — CPython `choice` for random-with-replacement,
    /// numpy `shuffle` + pop-from-end for shuffle-cycle, plain wrap for
    /// sequential-cycle. The expected sequences below were captured by
    /// executing the pinned oracle @ 62510dc2b (Pillow 12.2.0,
    /// numpy 2.5.4) on a cloud test host, not by replaying the native RNG.
    #[test]
    fn source_sampling_sequences_match_the_derived_source_stream() {
        const SEED: u64 = 1234;
        let dir = solid_color_source_dir(&SOURCE_COLORS);
        let indexed = index_directory(dir.path())
            .unwrap()
            .into_iter()
            .map(|source| match source {
                SourceImage::Path(path) => path,
                SourceImage::Bundled(_) => panic!("directory indexing returns paths"),
            })
            .collect::<Vec<_>>();
        let visible = (0..SOURCE_COLORS.len())
            .map(|index| dir.path().join(format!("source_{index}.png")))
            .collect::<Vec<_>>();
        assert_eq!(indexed, visible);

        // Random-with-replacement: one CPython `choice` per image. Oracle
        // capture: rng.init(1234); derive("dataset.image.source"); six
        // `choice` draws over [0, 1, 2, 3].
        let mut generator = NativeImageGenerator::new(
            directory_config(dir.path(), SourceImageSampling::RandomWithReplacement),
            RngRoot::new(Some(SEED)),
        )
        .unwrap();
        assert_eq!(generated_indexes(&mut generator, 6), vec![1, 0, 1, 0, 0, 0]);

        // Shuffle-cycle: each refill shuffles a fresh [0, 1, 2, 3] with the
        // numpy stream and pops from the end. Oracle capture: two shuffle
        // cycles on the same derived stream.
        let mut generator = NativeImageGenerator::new(
            directory_config(dir.path(), SourceImageSampling::ShuffleCycle),
            RngRoot::new(Some(SEED)),
        )
        .unwrap();
        assert_eq!(
            generated_indexes(&mut generator, 8),
            vec![2, 3, 1, 0, 2, 3, 0, 1]
        );

        // Sequential-cycle: sorted load order, wrapping.
        let mut generator = NativeImageGenerator::new(
            directory_config(dir.path(), SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(SEED)),
        )
        .unwrap();
        assert_eq!(generated_indexes(&mut generator, 6), vec![0, 1, 2, 3, 0, 1]);
    }

    /// Oracle parity for `ImageFormat.RANDOM`: the oracle chooses over
    /// `[PNG, JPEG]` (enum declaration order minus RANDOM) with
    /// `rng.derive("dataset.image.format")`, so the native format list must
    /// stay `[Png, Jpeg]` in that order. The expected draw sequence was
    /// captured by executing the pinned oracle (`oracle-probe.json` probe
    /// `oracle_format_sequence`: rng.init(77), six CPython `choice` draws).
    #[test]
    fn random_format_follows_the_derived_format_stream_in_oracle_order() {
        const SEED: u64 = 77;
        let config = SyntheticImageConfig {
            batch_size: 1,
            width: aiperf_core::rng::SamplingDistribution::fixed(4.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(4.0).unwrap(),
            format: SyntheticImageFormat::Random,
            ..SyntheticImageConfig::default()
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(SEED))).unwrap();
        let expected_prefixes: [&[u8]; 6] = [
            b"data:image/jpeg;base64,",
            b"data:image/png;base64,",
            b"data:image/png;base64,",
            b"data:image/jpeg;base64,",
            b"data:image/png;base64,",
            b"data:image/png;base64,",
        ];
        for prefix in expected_prefixes {
            let wire = generator.generate().unwrap().unwrap().wire;
            assert!(wire.starts_with(prefix), "expected prefix {prefix:?}");
        }
    }

    /// The constructor guard for direct callers. The oracle's composer never
    /// builds a generator for a disabled config (`ImageConfig.images_enabled`
    /// requires `batch_size > 0`); the native loader filters the same way and
    /// this guard keeps direct construction fail-closed.
    #[test]
    fn config_validation_rejects_zero_batch_size() {
        let config = SyntheticImageConfig {
            batch_size: 0,
            ..SyntheticImageConfig::default()
        };
        let message = validation_message(NativeImageGenerator::new(config, RngRoot::new(Some(1))));
        assert!(message.contains("batch_size > 0"), "{message}");
    }

    /// Oracle parity for the config validator
    /// `ImageConfig._validate_source_sampling_source`: noise has no finite
    /// pool, so shuffle/sequential sampling is a validation error, not a
    /// silent fallback.
    #[test]
    fn config_validation_rejects_finite_pool_sampling_for_noise() {
        for sampling in [
            SourceImageSampling::ShuffleCycle,
            SourceImageSampling::SequentialCycle,
        ] {
            let config = SyntheticImageConfig {
                batch_size: 1,
                source: SyntheticImageSource::Noise,
                source_sampling: sampling,
                ..SyntheticImageConfig::default()
            };
            let message =
                validation_message(NativeImageGenerator::new(config, RngRoot::new(Some(1))));
            assert!(message.contains("random-with-replacement"), "{message}");
        }
    }

    /// Oracle parity for `_load_source_image_paths_from_disk`
    /// at the pinned oracle: a missing directory
    /// (oracle `FileNotFoundError`), a non-directory (`NotADirectoryError`),
    /// and a directory without supported images (`ValueError`) all fail at
    /// indexing. The index-time extension filter is the `image` crate's
    /// known-extension list plus Pillow's `.jpe` alias. Leading-dot names are
    /// excluded before admission; enabled GIF/BMP/WebP codecs decode at
    /// generation just as they do through the oracle's registered extensions.
    #[test]
    fn directory_source_indexing_errors_match_oracle_conditions() {
        let root = tempfile::tempdir().unwrap();

        let missing = root.path().join("missing");
        let message = validation_message(NativeImageGenerator::new(
            directory_config(&missing, SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        ));
        assert!(message.contains("does not exist"), "{message}");

        let file = root.path().join("a_file.png");
        fs::write(&file, b"not a directory").unwrap();
        let message = validation_message(NativeImageGenerator::new(
            directory_config(&file, SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        ));
        assert!(message.contains("is not a directory"), "{message}");

        let empty = root.path().join("empty");
        fs::create_dir(&empty).unwrap();
        let message = validation_message(NativeImageGenerator::new(
            directory_config(&empty, SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        ));
        assert!(message.contains("no supported source images"), "{message}");

        // Extensions the image crate does not know at all are filtered at
        // indexing.
        let unknown_ext = root.path().join("unknown_ext");
        fs::create_dir(&unknown_ext).unwrap();
        fs::write(unknown_ext.join("notes.txt"), b"text").unwrap();
        fs::write(unknown_ext.join("payload.bin"), b"\x00\x01\x02").unwrap();
        let message = validation_message(NativeImageGenerator::new(
            directory_config(&unknown_ext, SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        ));
        assert!(message.contains("no supported source images"), "{message}");

        // A recognized extension with invalid contents indexes successfully,
        // then retires as unreadable at generation.
        let gif_only = root.path().join("gif_only");
        fs::create_dir(&gif_only).unwrap();
        fs::write(gif_only.join("animation.gif"), b"not a GIF").unwrap();
        let mut generator = NativeImageGenerator::new(
            directory_config(&gif_only, SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        )
        .unwrap();
        let message = validation_message(generator.generate());
        assert!(
            message.contains("no readable source images remain"),
            "{message}"
        );
    }

    /// A bracketed source directory is a literal path, not a glob character
    /// class that can select the matching sibling instead.
    #[test]
    fn custom_directory_treats_brackets_literally() {
        for matching_sibling in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let source = root.path().join("images[1]");
            fs::create_dir(&source).unwrap();
            let write_png = |path: &Path, color: [u8; 3]| {
                let buffer = ImageBuffer::<Rgb<u8>, _>::from_pixel(5, 5, Rgb(color));
                let mut encoded = Cursor::new(Vec::new());
                DynamicImage::ImageRgb8(buffer)
                    .write_to(&mut encoded, ImageFormat::Png)
                    .unwrap();
                fs::write(path, encoded.into_inner()).unwrap();
            };
            write_png(&source.join("source.png"), [0, 0, 255]);
            if matching_sibling {
                let sibling = root.path().join("images1");
                fs::create_dir(&sibling).unwrap();
                write_png(&sibling.join("other.png"), [255, 0, 0]);
            }

            let config = SyntheticImageConfig {
                width: aiperf_core::rng::SamplingDistribution::fixed(5.0).unwrap(),
                height: aiperf_core::rng::SamplingDistribution::fixed(5.0).unwrap(),
                ..directory_config(&source, SourceImageSampling::SequentialCycle)
            };
            let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(1))).unwrap();
            let generated = generator.generate().unwrap().unwrap();
            let encoded = generated
                .wire
                .strip_prefix(b"data:image/png;base64,")
                .expect("png data uri");
            let raw = STANDARD.decode(encoded).unwrap();
            let decoded = image::load_from_memory_with_format(&raw, ImageFormat::Png)
                .unwrap()
                .to_rgb8();
            assert_eq!(decoded.dimensions(), (5, 5));
            assert_eq!(
                decoded.get_pixel(0, 0).0,
                [0, 0, 255],
                "matching_sibling={matching_sibling}"
            );
        }
    }

    /// Oracle parity for `_retire_unreadable_source_image`
    /// at the pinned oracle: an
    /// unreadable indexed file is skipped and removed from every sampling
    /// structure; when nothing readable remains, generation fails (oracle
    /// `ValueError: No readable source images found ...`).
    #[test]
    fn unreadable_source_images_are_retired_until_none_remain() {
        let dir = tempfile::tempdir().unwrap();
        let valid = ImageBuffer::<Rgb<u8>, _>::from_pixel(4, 4, Rgb(SOURCE_COLORS[0]));
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(valid)
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        fs::write(dir.path().join("a_valid.png"), encoded.into_inner()).unwrap();
        fs::write(dir.path().join("b_corrupt.png"), b"not a png").unwrap();
        let mut generator = NativeImageGenerator::new(
            directory_config(dir.path(), SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        )
        .unwrap();
        // The corrupt entry retires on first encounter; the valid entry keeps
        // serving every subsequent draw.
        assert_eq!(generated_indexes(&mut generator, 4), vec![0, 0, 0, 0]);

        let corrupt_only = tempfile::tempdir().unwrap();
        fs::write(corrupt_only.path().join("only_corrupt.png"), b"garbage").unwrap();
        let mut generator = NativeImageGenerator::new(
            directory_config(corrupt_only.path(), SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        )
        .unwrap();
        let message = validation_message(generator.generate());
        assert!(
            message.contains("no readable source images remain"),
            "{message}"
        );
    }

    /// Pillow registers `.jpe` as a JPEG extension, while the image crate does
    /// not. Both the index and decoder must use the alias, case-insensitively.
    #[test]
    fn jpe_only_directory_indexes_and_decodes_all_sources() {
        let dir = tempfile::tempdir().unwrap();
        for (name, color) in [
            ("photo.jpe", SOURCE_COLORS[0]),
            ("PHOTO.JPE", SOURCE_COLORS[1]),
        ] {
            fs::write(
                dir.path().join(name),
                solid_color_image(color, ImageFormat::Jpeg),
            )
            .unwrap();
        }
        let mut generator = NativeImageGenerator::new(
            directory_config(dir.path(), SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        )
        .unwrap();
        assert_eq!(generator.sources.len(), 2);

        for _ in 0..2 {
            let generated = generator.generate().unwrap().unwrap();
            let encoded = generated
                .wire
                .strip_prefix(b"data:image/png;base64,")
                .expect("png data uri");
            let raw = STANDARD.decode(encoded).unwrap();
            let decoded = image::load_from_memory_with_format(&raw, ImageFormat::Png).unwrap();
            assert_eq!((decoded.width(), decoded.height()), (4, 4));
        }
        assert_eq!(generator.available, vec![0, 1]);
    }

    #[test]
    fn integer_gray_png_clips_to_luma16() {
        let image = DecodedSourceImage::GrayI32(
            ImageBuffer::from_raw(5, 1, vec![-5, 0, 40_000, 65_535, 70_000]).unwrap(),
        );
        let png = encode_source_with_pil_settings(&image, ImageFormat::Png).unwrap();
        let decoded = image::load_from_memory_with_format(&png, ImageFormat::Png).unwrap();
        assert_eq!(decoded.color(), image::ColorType::L16);
        assert_eq!(
            decoded
                .to_luma16()
                .pixels()
                .map(|pixel| pixel.0[0])
                .collect::<Vec<_>>(),
            vec![0, 0, 40_000, 65_535, 65_535]
        );
    }

    #[test]
    fn integer_gray_png_clips_after_resize() {
        // The exact Lanczos mean is (40000 + 90000) / 2 = 65000. Clipping the
        // source first would instead produce (40000 + 65535) / 2 = 52768.
        let image =
            DecodedSourceImage::GrayI32(ImageBuffer::from_raw(2, 1, vec![40_000, 90_000]).unwrap());
        let resized = image.resize_exact(1, 1);
        let png = encode_source_with_pil_settings(&resized, ImageFormat::Png).unwrap();
        let decoded = image::load_from_memory_with_format(&png, ImageFormat::Png).unwrap();
        assert_eq!(decoded.to_luma16().get_pixel(0, 0).0[0], 65_000);
    }

    #[test]
    fn integer_gray_jpeg_converts_to_rgb() {
        let image =
            DecodedSourceImage::GrayI32(ImageBuffer::from_raw(2, 1, vec![-5, 70_000]).unwrap());
        let jpeg = encode_source_with_pil_settings(&image, ImageFormat::Jpeg).unwrap();
        let decoded = image::load_from_memory_with_format(&jpeg, ImageFormat::Jpeg).unwrap();
        assert_eq!(decoded.color(), image::ColorType::Rgb8);
    }

    #[test]
    fn gif_bmp_and_lossless_webp_source_images_are_supported() {
        for (extension, encoded) in [
            ("gif", aiperf_test_support::media::PIL_SOURCE_GIF_BASE64),
            ("bmp", aiperf_test_support::media::PIL_SOURCE_BMP_BASE64),
            (
                "webp",
                aiperf_test_support::media::PIL_SOURCE_LOSSLESS_WEBP_BASE64,
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(format!("source.{extension}"));
            fs::write(&path, STANDARD.decode(encoded).unwrap()).unwrap();
            decode_source_path(&path)
                .unwrap_or_else(|error| panic!("{extension} source failed to decode: {error}"));
            let mut generator = NativeImageGenerator::new(
                directory_config(dir.path(), SourceImageSampling::SequentialCycle),
                RngRoot::new(Some(1)),
            )
            .unwrap();
            assert_eq!(
                generated_color(&generator.generate().unwrap().unwrap()),
                [7, 8, 9],
                "{extension} source must decode and generate a PNG"
            );
        }
    }

    #[test]
    fn ordinary_tiff_source_decodes_through_the_image_codec() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("ordinary.tiff"),
            solid_color_image(SOURCE_COLORS[0], ImageFormat::Tiff),
        )
        .unwrap();
        let mut generator = NativeImageGenerator::new(
            directory_config(dir.path(), SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        )
        .unwrap();
        assert_eq!(
            generated_color(&generator.generate().unwrap().unwrap()),
            SOURCE_COLORS[0]
        );
    }

    #[test]
    fn unsigned_integer_tiff_decodes_to_u32_samples() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("depth.tif");
        let mut encoded = Cursor::new(Vec::new());
        tiff::encoder::TiffEncoder::new(&mut encoded)
            .unwrap()
            .write_image::<tiff::encoder::colortype::Gray32>(1, 1, &[70_000])
            .unwrap();
        fs::write(&path, encoded.into_inner()).unwrap();
        match decode_source_path(&path).unwrap() {
            DecodedSourceImage::GrayU32(image) => {
                assert_eq!(image.dimensions(), (1, 1));
                assert_eq!(image.get_pixel(0, 0).0[0], 70_000);
            }
            other => panic!("expected unsigned integer grayscale, got {other:?}"),
        }
    }

    fn gray32_tiff(sample: u32) -> Vec<u8> {
        let mut encoded = Cursor::new(Vec::new());
        tiff::encoder::TiffEncoder::new(&mut encoded)
            .unwrap()
            .write_image::<tiff::encoder::colortype::Gray32>(1, 1, &[sample])
            .unwrap();
        encoded.into_inner()
    }

    /// The integer-TIFF fallback decodes the buffer the primary codec refused,
    /// not a reopened path: replacing the file after acquisition changes
    /// nothing, and both decoders see the acquired bytes.
    #[test]
    fn primary_and_integer_tiff_decoders_consume_the_same_acquired_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("depth.tif");
        fs::write(&path, gray32_tiff(70_000)).unwrap();
        let acquired = read_local_media(&path, MAX_MEDIA_BODY_BYTES).unwrap();
        // Substitute an ordinary TIFF that the primary codec would accept.
        fs::write(
            &path,
            solid_color_image(SOURCE_COLORS[0], ImageFormat::Tiff),
        )
        .unwrap();
        // The primary codec refuses the acquired Gray32 bytes, and the fallback
        // decodes those same bytes rather than the substituted file.
        assert!(
            image::ImageReader::with_format(Cursor::new(&acquired), ImageFormat::Tiff)
                .decode()
                .is_err()
        );
        match decode_source_bytes(&acquired, ImageFormat::Tiff).unwrap() {
            DecodedSourceImage::GrayU32(image) => assert_eq!(image.get_pixel(0, 0).0[0], 70_000),
            other => panic!("expected the acquired integer TIFF, got {other:?}"),
        }

        // The reverse: acquired ordinary bytes decode through the primary
        // codec even after the path is replaced with garbage.
        let acquired = read_local_media(&path, MAX_MEDIA_BODY_BYTES).unwrap();
        fs::write(&path, b"garbage").unwrap();
        assert!(matches!(
            decode_source_bytes(&acquired, ImageFormat::Tiff).unwrap(),
            DecodedSourceImage::Dynamic(_)
        ));
        fs::remove_file(&path).unwrap();
        assert!(matches!(
            decode_source_bytes(&acquired, ImageFormat::Tiff).unwrap(),
            DecodedSourceImage::Dynamic(_)
        ));
    }

    /// A keyed 16-bit grayscale source asked for a format the generator does not
    /// emit is an encoding error, not a panic, and is refused before any copy of
    /// its raster.
    #[test]
    fn keyed_gray16_source_refuses_an_unsupported_output_format() {
        let source = DecodedSourceImage::KeyedGray16 {
            image: ImageBuffer::from_pixel(2, 2, Luma([40_000_u16])),
            transparency: 5,
        };
        let error = encode_source_with_pil_settings(&source, ImageFormat::Gif)
            .expect_err("GIF is not an output format");
        assert!(
            matches!(&error, DatasetError::Validation(message)
                if message.contains("unsupported output format")),
            "{error}"
        );
    }

    /// Variant, geometry and raw samples of a decoded source, for equality.
    fn decoded_fingerprint(image: &DecodedSourceImage) -> (&'static str, (u32, u32), Vec<u8>) {
        match image {
            DecodedSourceImage::Dynamic(image) => (
                "dynamic",
                (image.width(), image.height()),
                image.as_bytes().to_vec(),
            ),
            DecodedSourceImage::KeyedGray16 {
                image,
                transparency,
            } => (
                "keyed16",
                image.dimensions(),
                image
                    .as_raw()
                    .iter()
                    .chain([transparency])
                    .flat_map(|s| s.to_le_bytes())
                    .collect(),
            ),
            DecodedSourceImage::GrayI32(image) => (
                "i32",
                image.dimensions(),
                image
                    .as_raw()
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect(),
            ),
            DecodedSourceImage::GrayU32(image) => (
                "u32",
                image.dimensions(),
                image
                    .as_raw()
                    .iter()
                    .flat_map(|s| s.to_le_bytes())
                    .collect(),
            ),
        }
    }

    /// Both decoders run from one acquisition: after the bytes are acquired
    /// the path is made unreadable and then removed, and decoding the acquired
    /// buffer still yields exactly what the path-level decode produced, for a
    /// source the primary codec accepts and for one only the integer-TIFF
    /// fallback accepts. A second open would fail on the missing path.
    #[test]
    fn primary_and_tiff_decode_need_no_second_open_after_acquisition() {
        let dir = tempfile::tempdir().unwrap();
        for (name, encoded, variant) in [
            (
                "ordinary.tiff",
                solid_color_image(SOURCE_COLORS[1], ImageFormat::Tiff),
                "dynamic",
            ),
            ("depth.tif", gray32_tiff(70_000), "u32"),
        ] {
            let path = dir.path().join(name);
            fs::write(&path, encoded).unwrap();
            let reference = decoded_fingerprint(&decode_source_path(&path).unwrap());
            assert_eq!(reference.0, variant, "{name} took the wrong decoder");

            let acquired = read_local_media(&path, MAX_MEDIA_BODY_BYTES).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
            }
            fs::remove_file(&path).unwrap();
            assert!(decode_source_path(&path).is_err(), "the path is gone");
            let decoded = decode_source_bytes(&acquired, ImageFormat::Tiff).unwrap();
            assert_eq!(decoded_fingerprint(&decoded), reference, "{name}");
        }
    }

    /// A directory entry admitted by extension alone is read only if it is a
    /// regular file: a FIFO named `*.png` or a `*.png` symlink to a device is
    /// retired without blocking, and a symlink to a regular image still serves.
    #[cfg(unix)]
    #[test]
    fn non_regular_directory_sources_are_retired_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("a_fifo.png");
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path for the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        std::os::unix::fs::symlink("/dev/zero", dir.path().join("b_device.png")).unwrap();
        let blob = tempfile::tempdir().unwrap();
        let target = blob.path().join("blob");
        fs::write(
            &target,
            solid_color_image(SOURCE_COLORS[1], ImageFormat::Png),
        )
        .unwrap();
        std::os::unix::fs::symlink(&target, dir.path().join("c_linked.png")).unwrap();
        let mut generator = NativeImageGenerator::new(
            directory_config(dir.path(), SourceImageSampling::SequentialCycle),
            RngRoot::new(Some(1)),
        )
        .unwrap();
        assert_eq!(generator.sources.len(), 3);
        assert_eq!(
            generated_color(&generator.generate().unwrap().unwrap()),
            SOURCE_COLORS[1]
        );
        assert_eq!(generator.available, vec![2]);
    }

    #[test]
    fn signed_integer_resize_preserves_negative_samples() {
        let image = DecodedSourceImage::GrayI32(ImageBuffer::from_pixel(2, 2, Luma([-5])));
        match image.resize_exact(4, 4) {
            DecodedSourceImage::GrayI32(resized) => {
                assert_eq!(resized.dimensions(), (4, 4));
                assert!(resized.pixels().all(|pixel| pixel.0[0] == -5));
            }
            other => panic!("expected signed integer grayscale, got {other:?}"),
        }
    }

    #[test]
    fn integer_resize_preserves_signed_and_unsigned_maximum_samples() {
        let signed = resize_integer_gray(&ImageBuffer::from_pixel(2, 2, Luma([i32::MAX])), 4, 4);
        assert!(signed.pixels().all(|pixel| pixel.0[0] == i32::MAX));

        let unsigned = resize_integer_gray(&ImageBuffer::from_pixel(2, 2, Luma([u32::MAX])), 4, 4);
        assert!(unsigned.pixels().all(|pixel| pixel.0[0] == u32::MAX));
    }

    #[test]
    fn signed_integer_tiff_source_encodes_as_clipped_luma16_png() {
        let dir = tempfile::tempdir().unwrap();
        let mut encoded = Cursor::new(Vec::new());
        tiff::encoder::TiffEncoder::new(&mut encoded)
            .unwrap()
            .write_image::<tiff::encoder::colortype::GrayI32>(5, 5, &[70_000; 25])
            .unwrap();
        fs::write(dir.path().join("depth.tif"), encoded.into_inner()).unwrap();
        let config = SyntheticImageConfig {
            width: aiperf_core::rng::SamplingDistribution::fixed(10.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(10.0).unwrap(),
            ..directory_config(dir.path(), SourceImageSampling::SequentialCycle)
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(1))).unwrap();

        let generated = generator.generate().unwrap().unwrap();
        let raw = STANDARD
            .decode(
                generated
                    .wire
                    .strip_prefix(b"data:image/png;base64,")
                    .unwrap(),
            )
            .unwrap();
        let decoded = image::load_from_memory_with_format(&raw, ImageFormat::Png).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (10, 10));
        assert_eq!(decoded.color(), image::ColorType::L16);
        assert!(
            decoded
                .to_luma16()
                .pixels()
                .all(|pixel| pixel.0[0] == 65_535)
        );
    }

    /// Oracle parity for `encode_image`: the oracle converts every non-RGB
    /// mode to RGB before JPEG encoding, so an RGBA directory source encodes
    /// successfully. Note the
    /// `image` crate's JPEG encoder also converts RGBA on its own
    /// (`make_compatible_img`, image 0.25.10), so this case passes with or
    /// without the conversion in `encode_with_pil_settings`; it stays as a
    /// both-engines-accept witness. The case that distinguishes the
    /// conversion is grayscale — see `grayscale_source_encodes_as_rgb_jpeg`.
    #[test]
    fn rgba_source_converts_to_rgb_for_jpeg() {
        let dir = tempfile::tempdir().unwrap();
        let rgba = ImageBuffer::<image::Rgba<u8>, _>::from_pixel(4, 4, image::Rgba([9, 8, 7, 128]));
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(rgba)
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        fs::write(dir.path().join("rgba_source.png"), encoded.into_inner()).unwrap();
        let config = SyntheticImageConfig {
            format: SyntheticImageFormat::Jpeg,
            ..directory_config(dir.path(), SourceImageSampling::SequentialCycle)
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(3))).unwrap();
        let wire = generator.generate().unwrap().unwrap().wire;
        assert!(wire.starts_with(b"data:image/jpeg;base64,"), "{wire:?}");
    }

    /// The case that distinguishes the JPEG RGB conversion: a grayscale
    /// (Luma8) source. The `image` crate's JPEG encoder keeps Luma8 as a
    /// 1-channel grayscale JPEG, while the oracle converts to RGB first —
    /// executed oracle probe (`oracle-probe.json` `oracle_jpeg_encode`):
    /// `grayscale_source_decoded_mode == "RGB"`. With the conversion in
    /// `encode_with_pil_settings`, the native JPEG must decode as 3-channel
    /// RGB; without it this assertion fails with `L8`.
    #[test]
    fn grayscale_source_encodes_as_rgb_jpeg() {
        let dir = tempfile::tempdir().unwrap();
        let gray = ImageBuffer::<image::Luma<u8>, _>::from_pixel(4, 4, image::Luma([128]));
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageLuma8(gray)
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        fs::write(dir.path().join("gray_source.png"), encoded.into_inner()).unwrap();
        let config = SyntheticImageConfig {
            format: SyntheticImageFormat::Jpeg,
            ..directory_config(dir.path(), SourceImageSampling::SequentialCycle)
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(3))).unwrap();
        let wire = generator.generate().unwrap().unwrap().wire;
        let raw = STANDARD
            .decode(
                wire.strip_prefix(b"data:image/jpeg;base64,")
                    .expect("jpeg data uri"),
            )
            .unwrap();
        let decoded = image::load_from_memory_with_format(&raw, ImageFormat::Jpeg).unwrap();
        assert_eq!(
            decoded.color(),
            image::ColorType::Rgb8,
            "oracle converts grayscale to RGB before JPEG; native must not \
             emit a 1-channel grayscale JPEG"
        );
    }

    /// First pixel of a generated JPEG data URI, decoded to RGB.
    fn generated_jpeg_pixel(source: &Path) -> [u8; 3] {
        let config = SyntheticImageConfig {
            format: SyntheticImageFormat::Jpeg,
            ..directory_config(source, SourceImageSampling::SequentialCycle)
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(3))).unwrap();
        let wire = generator.generate().unwrap().unwrap().wire;
        let raw = STANDARD
            .decode(
                wire.strip_prefix(b"data:image/jpeg;base64,")
                    .expect("jpeg data uri"),
            )
            .unwrap();
        image::load_from_memory_with_format(&raw, ImageFormat::Jpeg)
            .unwrap()
            .to_rgb8()
            .get_pixel(0, 0)
            .0
    }

    /// Pillow reads a 16-bit grayscale-alpha PNG as 8-bit RGBA by keeping each
    /// sample's high byte, so luma 40000 reaches the JPEG as 156. The shared
    /// encoder clips an unreduced `LumaA16` like `I;16`, so synthetic sources
    /// must be reduced by the same decoder as the other image surfaces.
    #[test]
    fn sixteen_bit_grayscale_alpha_source_reduces_like_pillow_before_jpeg() {
        let dir = tempfile::tempdir().unwrap();
        let source =
            ImageBuffer::<image::LumaA<u16>, _>::from_pixel(4, 4, image::LumaA([40_000, 65_535]));
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageLumaA16(source)
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        fs::write(dir.path().join("la16.png"), encoded.into_inner()).unwrap();
        let [red, green, blue] = generated_jpeg_pixel(dir.path());
        for channel in [red, green, blue] {
            assert!(
                channel.abs_diff(156) <= 3,
                "high-byte reduction expected near 156, got {red},{green},{blue}"
            );
        }
    }

    /// A 16-bit grayscale PNG with a `tRNS` key stays `I;16` in Pillow, so its
    /// JPEG conversion clips 40000 to 255; the key never reaches the JPEG.
    #[test]
    fn keyed_sixteen_bit_grayscale_source_clips_like_pillow_before_jpeg() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("keyed.png"), keyed_gray16_png(40_000, 5)).unwrap();
        let [red, green, blue] = generated_jpeg_pixel(dir.path());
        for channel in [red, green, blue] {
            assert!(
                channel >= 250,
                "clip expected near 255, got {red},{green},{blue}"
            );
        }
    }

    /// A constant 4x4 16-bit grayscale PNG with a `tRNS` key spliced after IHDR.
    fn keyed_gray16_png(sample: u16, key: u16) -> Vec<u8> {
        let source = ImageBuffer::<Luma<u16>, _>::from_pixel(4, 4, Luma([sample]));
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageLuma16(source)
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        let mut png = encoded.into_inner();
        let after_ihdr = 8 + 12 + 13;
        let mut chunk = 2_u32.to_be_bytes().to_vec();
        chunk.extend_from_slice(b"tRNS");
        chunk.extend_from_slice(&key.to_be_bytes());
        let crc = crc32fast::hash(&chunk[4..]);
        chunk.extend_from_slice(&crc.to_be_bytes());
        png.splice(after_ihdr..after_ihdr, chunk);
        png
    }

    /// The oracle opens a keyed 16-bit grayscale source as `I;16` with its key,
    /// resizes it, and saves PNG with the key, so the generated PNG keeps color
    /// type 0, depth 16, the samples and `tRNS` (Pillow 13.0.0: `I;16`, 40000,
    /// transparency 5) instead of an RGBA PNG Pillow reads as 156. The 8x6
    /// target forces a real Lanczos3 resample of the 4x4 keyed source.
    #[test]
    fn keyed_sixteen_bit_grayscale_source_keeps_i16_and_its_key_in_png() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("keyed.png"), keyed_gray16_png(40_000, 5)).unwrap();
        let config = SyntheticImageConfig {
            width: aiperf_core::rng::SamplingDistribution::fixed(8.0).unwrap(),
            height: aiperf_core::rng::SamplingDistribution::fixed(6.0).unwrap(),
            ..directory_config(dir.path(), SourceImageSampling::SequentialCycle)
        };
        let mut generator = NativeImageGenerator::new(config, RngRoot::new(Some(3))).unwrap();
        let wire = generator.generate().unwrap().unwrap().wire;
        let png = STANDARD
            .decode(
                wire.strip_prefix(b"data:image/png;base64,")
                    .expect("png data uri"),
            )
            .unwrap();
        assert_eq!((png[24], png[25]), (16, 0), "IHDR depth/color type");
        assert_eq!(png_gray16_transparency(&png), Some(5), "tRNS key");
        let decoded = image::load_from_memory_with_format(&png, ImageFormat::Png)
            .unwrap()
            .into_luma_alpha16();
        assert_eq!(decoded.dimensions(), (8, 6));
        assert!(
            decoded
                .pixels()
                .all(|pixel| pixel.0[0].abs_diff(40_000) <= 1 && pixel.0[1] == u16::MAX),
            "resampled samples must stay 16-bit and opaque"
        );
    }
}
