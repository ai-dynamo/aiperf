// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenSSL-compatible X.501 NAME canonicalization for CA-directory filenames.
//!
//! OpenSSL's `X509_NAME_hash_ex` hashes the canonical NAME contents, not the
//! outer SEQUENCE header. Attribute OIDs and RDN structure stay intact; string
//! values become UTF8 (single-byte string types are read as ISO-8859-1, as
//! OpenSSL does), lose leading/trailing/repeated whitespace, and lowercase
//! ASCII only. The first four digest bytes form the little-endian hash used by
//! OpenSSL's `SSL_CERT_DIR` filenames.

use asn1_rs::{Any, Class, Tag, ToDer};
use sha1::{Digest, Sha1};
use x509_parser::prelude::X509Certificate;
use x509_parser::x509::X509Name;

fn der_length(length: usize) -> Vec<u8> {
    if length < 128 {
        return vec![length as u8];
    }
    let bytes = length.to_be_bytes();
    let first = bytes
        .iter()
        .position(|byte| *byte != 0)
        .unwrap_or(bytes.len());
    let mut encoded = Vec::with_capacity(1 + bytes.len() - first);
    encoded.push(0x80 | (bytes.len() - first) as u8);
    encoded.extend_from_slice(&bytes[first..]);
    encoded
}

fn der(tag: u32, content: &[u8]) -> Vec<u8> {
    let mut encoded = Vec::with_capacity(1 + 4 + content.len());
    encoded.push(tag as u8);
    encoded.extend_from_slice(&der_length(content.len()));
    encoded.extend_from_slice(content);
    encoded
}

fn string_to_utf8(any: &Any<'_>) -> Option<Vec<u8>> {
    match any.tag() {
        Tag::Utf8String => std::str::from_utf8(any.data)
            .ok()
            .map(|text| text.as_bytes().to_vec()),
        // `ASN1_STRING_to_UTF8` reads every admitted single-byte string type
        // (T61, Printable, IA5) as ISO-8859-1: each byte becomes U+00XX
        // whatever the type's own character set allows. A byte outside that set
        // is therefore kept, and bytes that happen to form valid UTF-8 are
        // re-encoded rather than passed through.
        Tag::T61String | Tag::PrintableString | Tag::Ia5String => Some(
            any.data
                .iter()
                .map(|byte| char::from(*byte))
                .collect::<String>()
                .into_bytes(),
        ),
        Tag::BmpString => {
            if !any.data.len().is_multiple_of(2) {
                return None;
            }
            let mut text = String::new();
            for chunk in any.data.as_chunks::<2>().0 {
                let unit = u16::from_be_bytes(*chunk);
                // OpenSSL converts each BMPString code unit independently and
                // UTF8_putc rejects surrogates; a paired sequence is invalid
                // too, rather than being combined as UTF-16.
                if (0xd800..=0xdfff).contains(&unit) {
                    return None;
                }
                text.push(char::from_u32(u32::from(unit))?);
            }
            Some(text.into_bytes())
        }
        Tag::UniversalString => {
            if !any.data.len().is_multiple_of(4) {
                return None;
            }
            let mut text = String::new();
            for chunk in any.data.as_chunks::<4>().0 {
                let codepoint = u32::from_be_bytes(*chunk);
                text.push(char::from_u32(codepoint)?);
            }
            Some(text.into_bytes())
        }
        _ => None,
    }
}

fn is_openssl_space(byte: u8) -> bool {
    byte.is_ascii_whitespace() || byte == 0x0b
}

fn canonical_string(any: &Any<'_>) -> Option<Vec<u8>> {
    let utf8 = string_to_utf8(any)?;
    let mut start = 0;
    let mut end = utf8.len();
    while start < end && is_openssl_space(utf8[start]) {
        start += 1;
    }
    while end > start && is_openssl_space(utf8[end - 1]) {
        end -= 1;
    }
    let mut canonical = Vec::with_capacity(end - start);
    let mut in_space = false;
    for byte in &utf8[start..end] {
        if is_openssl_space(*byte) {
            if !in_space {
                canonical.push(b' ');
            }
            in_space = true;
        } else {
            canonical.push(if byte.is_ascii() {
                byte.to_ascii_lowercase()
            } else {
                *byte
            });
            in_space = false;
        }
    }
    Some(der(Tag::Utf8String.0, &canonical))
}

fn canonical_name(name: &X509Name<'_>) -> Option<Vec<u8>> {
    let mut encoded = Vec::new();
    for rdn in name.iter() {
        let mut entries = Vec::new();
        for attribute in rdn.iter() {
            let value = attribute.attr_value();
            // OpenSSL's X.501 decoder accepts only UNIVERSAL values in its
            // ASN1_PRINTABLE tag mask. In particular, VisibleString,
            // GeneralString and non-string tags reject the whole NAME even
            // when their payload happens to be valid UTF-8.
            if value.class() != Class::Universal
                || !matches!(
                    value.tag().0,
                    3 | 7 | 8 | 9 | 11 | 12 | 13 | 14 | 15 | 16 | 18 | 19 | 20 | 22 | 28 | 29 | 30
                )
            {
                return None;
            }
            let oid = attribute.attr_type().to_der_vec().ok()?;
            let value = if matches!(
                value.tag(),
                Tag::Utf8String
                    | Tag::PrintableString
                    | Tag::T61String
                    | Tag::Ia5String
                    | Tag::BmpString
                    | Tag::UniversalString
            ) {
                canonical_string(value)?
            } else {
                value.to_der_vec().ok()?
            };
            entries.push(der(Tag::Sequence.0 | 0x30, &[oid, value].concat()));
        }
        entries.sort();
        encoded.extend(der(Tag::Set.0 | 0x30, &entries.concat()));
    }
    Some(encoded)
}

/// Return whether OpenSSL can decode both X.501 names in a certificate.
///
/// `x509-parser` deliberately preserves attribute values as raw ASN.1. OpenSSL
/// instead decodes their string encodings while loading a certificate, so DER
/// parsing alone is not sufficient for CA-file compatibility.
pub(crate) fn openssl_certificate_names_are_decodable(certificate: &X509Certificate<'_>) -> bool {
    canonical_name(&certificate.tbs_certificate.subject).is_some()
        && canonical_name(&certificate.tbs_certificate.issuer).is_some()
}

/// Return OpenSSL's `X509_NAME_hash_ex` for one DER-encoded certificate.
pub fn openssl_subject_hash(certificate: &[u8]) -> Option<u32> {
    let (_, certificate) = x509_parser::parse_x509_certificate(certificate).ok()?;
    let canonical = canonical_name(&certificate.tbs_certificate.subject)?;
    let digest = Sha1::digest(&canonical);
    Some(u32::from_le_bytes(digest[..4].try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRIVATE_CA: &str = r#"-----BEGIN CERTIFICATE-----
MIIBiTCCATCgAwIBAgIUHWiVYIvMMWoZEFYvSz46COf2FqowCgYIKoZIzj0EAwIw
HTEbMBkGA1UEAwwSUnVzdGxzIFJvYnVzdCBSb290MCAXDTc1MDEwMTAwMDAwMFoY
DzQwOTYwMTAxMDAwMDAwWjAmMSQwIgYDVQQDDBtSdXN0bHMgUm9idXN0IFJvb3Qg
LSBSdW5nIDIwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAATAOCcBD7dXjmAZ3te5
D47cCJ9ec93PWv7BKYIL826CJsKfXQOGrBTthLm77hXLhHu6uv8E5QXNLZpfowLQ
Do1ao0MwQTAPBgNVHQ8BAf8EBQMDB4QAMB0GA1UdDgQWBBRdza76r11Ok9vRmlg6
Nn/wL/N+jTAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0cAMEQCIFmZrXeK
hnfkahocvkhhNT3cDv1LWf6WBoFaCiBwZXFPAiARaKRiSCMG7PCHmSqFe82TBVmL
odHGogAVax1Dh/aYAA==
-----END CERTIFICATE-----
"#;

    #[test]
    fn subject_hash_matches_openssl_canonical_name() {
        let certificate = x509_parser::pem::parse_x509_pem(PRIVATE_CA.as_bytes())
            .unwrap()
            .1
            .contents;
        assert_eq!(openssl_subject_hash(&certificate), Some(0xef21e5b4));
    }

    #[test]
    fn invalid_certificate_is_not_a_hash_candidate() {
        assert_eq!(openssl_subject_hash(b"not a certificate"), None);
    }

    fn attribute(value: &'static [u8]) -> x509_parser::x509::AttributeTypeAndValue<'static> {
        use asn1_rs::{Any, Oid};
        use std::borrow::Cow;
        x509_parser::x509::AttributeTypeAndValue::new(
            Oid::new(Cow::Borrowed(&[0x55, 0x04, 0x03])),
            Any::from_tag_and_data(Tag::PrintableString, value),
        )
    }

    #[test]
    fn multi_valued_rdn_entries_are_der_sorted() {
        let name = X509Name::new(
            vec![x509_parser::x509::RelativeDistinguishedName::new(vec![
                attribute(b"Z"),
                attribute(b"a"),
            ])],
            &[],
        );
        let canonical = canonical_name(&name).unwrap();
        let a = canonical.iter().position(|byte| *byte == b'a').unwrap();
        let z = canonical.iter().position(|byte| *byte == b'z').unwrap();
        assert!(
            a < z,
            "DER SET sorting must put the lowercased a entry first"
        );
    }

    #[test]
    fn numeric_string_keeps_its_original_der() {
        use asn1_rs::{Any, Oid};
        use std::borrow::Cow;
        let attribute = x509_parser::x509::AttributeTypeAndValue::new(
            Oid::new(Cow::Borrowed(&[0x55, 0x04, 0x03])),
            Any::from_tag_and_data(Tag::NumericString, b"123"),
        );
        let original = attribute.attr_value().to_der_vec().unwrap();
        let name = X509Name::new(
            vec![x509_parser::x509::RelativeDistinguishedName::new(vec![
                attribute,
            ])],
            &[],
        );
        let canonical = canonical_name(&name).unwrap();
        assert!(
            canonical
                .windows(original.len())
                .any(|window| window == original)
        );
    }

    #[test]
    fn vertical_tab_uses_openssl_whitespace_rules() {
        let name = X509Name::new(
            vec![x509_parser::x509::RelativeDistinguishedName::new(vec![
                attribute(b"  A\t\x0bB  "),
            ])],
            &[],
        );
        let canonical = canonical_name(&name).unwrap();
        assert!(canonical.windows(3).any(|window| window == b"a b"));
        assert!(!canonical.contains(&0x0b));
    }

    /// `CN=` a PrintableString holding the single byte 0xE9, which is outside
    /// PrintableString's character set. It is `PRIVATE_CA` with its subject
    /// replaced and its signature left as is: neither OpenSSL nor this parser
    /// verifies a signature on load. Its subject hash, `7799dc1a`, comes from
    /// `openssl x509 -inform DER -noout -subject_hash` under OpenSSL 3.0.22.
    const PRINTABLE_STRING_LATIN1_SUBJECT: &str = r#"-----BEGIN CERTIFICATE-----
MIIBbzCCARagAwIBAgIUHWiVYIvMMWoZEFYvSz46COf2FqowCgYIKoZIzj0EAwIw
HTEbMBkGA1UEAwwSUnVzdGxzIFJvYnVzdCBSb290MCAXDTc1MDEwMTAwMDAwMFoY
DzQwOTYwMTAxMDAwMDAwWjAMMQowCAYDVQQDEwHpMFkwEwYHKoZIzj0CAQYIKoZI
zj0DAQcDQgAEwDgnAQ+3V45gGd7XuQ+O3AifXnPdz1r+wSmCC/NugibCn10DhqwU
7YS5u+4Vy4R7urr/BOUFzS2aX6MC0A6NWqNDMEEwDwYDVR0PAQH/BAUDAweEADAd
BgNVHQ4EFgQUXc2u+q9dTpPb0ZpYOjZ/8C/zfo0wDwYDVR0TAQH/BAUwAwEB/zAK
BggqhkjOPQQDAgNHADBEAiBZma13ioZ35GoaHL5IYTU93A79S1n+lgaBWgogcGVx
TwIgEWikYkgjBuzwh5kqhXvNkwVZi6HRxqIAFWsdQ4f2mAA=
-----END CERTIFICATE-----
"#;

    #[test]
    fn printable_string_subject_hashes_as_latin1_like_openssl() {
        let certificate =
            x509_parser::pem::parse_x509_pem(PRINTABLE_STRING_LATIN1_SUBJECT.as_bytes())
                .unwrap()
                .1
                .contents;
        assert_eq!(openssl_subject_hash(&certificate), Some(0x7799_dc1a));
    }

    #[test]
    fn single_byte_string_bytes_are_read_as_latin1() {
        for (value, expected) in [
            // U+00E9 is C3 A9 in UTF-8.
            (&b"\xe9"[..], &[0xc3, 0xa9][..]),
            // Bytes that already form valid UTF-8 are still two Latin-1
            // characters, U+00C3 U+00A9, and are re-encoded.
            (&b"\xc3\xa9"[..], &[0xc3, 0x83, 0xc2, 0xa9][..]),
        ] {
            let name = X509Name::new(
                vec![x509_parser::x509::RelativeDistinguishedName::new(vec![
                    attribute(value),
                ])],
                &[],
            );
            let canonical = canonical_name(&name).unwrap();
            assert!(
                canonical
                    .windows(expected.len())
                    .any(|window| window == expected),
                "{value:02x?} canonicalized to {canonical:02x?}"
            );
        }
    }

    #[test]
    fn bmp_string_rejects_lone_and_paired_surrogates_like_openssl() {
        for value in [
            &b"\xd8\x00"[..],         // Lone high surrogate.
            &b"\xd8\x00\xdc\x00"[..], // U+10000 in UTF-16, but invalid BMPString to OpenSSL.
        ] {
            let value = Any::from_tag_and_data(Tag::BmpString, value);
            assert!(canonical_string(&value).is_none());
        }
        let private_use = Any::from_tag_and_data(Tag::BmpString, &b"\xe0\x00"[..]);
        assert!(canonical_string(&private_use).is_some());
    }
}
