// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Processor geometry is required evidence; image dimensions are not a model.

use crate::hosted::EmbedError;
#[cfg(test)]
use crate::hosted::{EncoderGeometry, MediaKind, MediaSpan};

/// Hosted media resolution that never performs file or network I/O.
///
/// Text and already-encoded values pass through borrowed. Geometry admission is
/// a separate decision: an encoded image may still be refused for missing
/// processor geometry, but it never causes a read at this boundary.
pub(crate) struct HostedMediaResolver;

impl crate::dataset::MediaResolver for HostedMediaResolver {
    fn resolve<'a>(
        &self,
        kind: crate::dataset::model::MediaKind,
        authored: &'a str,
    ) -> Result<std::borrow::Cow<'a, [u8]>, crate::dataset::DatasetError> {
        if kind == crate::dataset::model::MediaKind::Text
            || crate::dataset::media::is_already_encoded(kind, authored)
        {
            return Ok(std::borrow::Cow::Borrowed(authored.as_bytes()));
        }
        Err(crate::dataset::DatasetError::Validation(
            "hosted media reference requires file or network I/O; only text and already-encoded values are accepted".into(),
        ))
    }
}

/// Refuse absent processor evidence without fabricating an image or token span.
pub fn missing_image_geometry() -> EmbedError {
    EmbedError::Unsupported {
        what: "image encoder geometry".into(),
        why: "the loader has no processor-supplied geometry and embedding_bytes; pixel dimensions are not an encoder model".into(),
    }
}

#[cfg(test)]
pub fn image_span(
    identity: u64,
    token_start: u32,
    token_end: u32,
    processor: Option<(EncoderGeometry, u64)>,
) -> Result<MediaSpan, EmbedError> {
    let (encoder, embedding_bytes) = processor.ok_or_else(missing_image_geometry)?;
    if token_end <= token_start
        || encoder.sequences == 0
        || encoder.patch_tokens == 0
        || encoder.transformer_tokens == 0
        || encoder.output_tokens != token_end - token_start
        || embedding_bytes == 0
    {
        return Err(EmbedError::Unsupported {
            what: "image encoder geometry".into(),
            why: "processor geometry must be nonempty and match the prompt placeholder span".into(),
        });
    }
    Ok(MediaSpan {
        kind: MediaKind::Image,
        identity,
        token_start,
        token_end,
        encoder,
        embedding_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_without_processor_geometry_is_refused_not_estimated() {
        assert!(
            matches!(image_span(7, 0, 16, None), Err(EmbedError::Unsupported { what, .. }) if what.contains("geometry"))
        );
    }

    #[test]
    fn processor_geometry_and_embedding_bytes_are_preserved_exactly() {
        let geometry = EncoderGeometry {
            sequences: 2,
            patch_tokens: 12,
            transformer_tokens: 14,
            output_tokens: 8,
        };
        let span = image_span(7, 3, 11, Some((geometry, 4096))).unwrap();
        assert_eq!(span.encoder, geometry);
        assert_eq!(span.embedding_bytes, 4096);
        assert_eq!((span.token_start, span.token_end), (3, 11));
    }
}
