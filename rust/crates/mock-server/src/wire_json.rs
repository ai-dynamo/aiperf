// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! JSON writers for the mock's own response DTOs.
//!
//! Every response body the mock emits is either a `serde_json::Value`, a string,
//! or one of this crate's derived wire structs (string field names, integer and
//! float counts, strings, nested derived structs, `Value`s). For those inputs
//! serde_json cannot fail: it only errors when the writer errors, when a map has
//! a non-string key, or when a hand-written `Serialize` impl returns an error. A
//! `Vec<u8>` writer never errors, and the crate's wire types have neither of the
//! other two. These helpers are the single place that relies on that invariant,
//! so callers do not each carry a panic site.
//!
//! The contract is on the caller: pass only this crate's response DTOs. A type
//! with a non-string map key or a fallible custom `Serialize` must not use these
//! helpers; serialize it fallibly and surface the error instead.

use serde::Serialize;
use serde_json::Value;

/// Append `value` to `buf` as compact JSON.
#[expect(
    clippy::expect_used,
    reason = "invariant: serializing a mock response DTO into a Vec<u8> cannot fail \
              (the Vec writer never errors; the DTOs have string keys and no fallible \
              custom Serialize), see the module contract"
)]
pub(crate) fn write<T: Serialize + ?Sized>(buf: &mut Vec<u8>, value: &T) {
    serde_json::to_writer(buf, value).expect("mock response DTOs always serialize");
}

/// Compact JSON bytes of `value`.
pub(crate) fn to_vec<T: Serialize + ?Sized>(value: &T) -> Vec<u8> {
    // Match serde_json::to_vec's initial reservation.
    let mut buf = Vec::with_capacity(128);
    write(&mut buf, value);
    buf
}

/// `value` as a `serde_json::Value`, for responses that are patched after
/// construction.
#[expect(
    clippy::expect_used,
    reason = "invariant: converting a mock response DTO to a Value cannot fail \
              (the DTOs have string keys and no fallible custom Serialize), see the \
              module contract"
)]
pub(crate) fn to_value<T: Serialize + ?Sized>(value: &T) -> Value {
    serde_json::to_value(value).expect("mock response DTOs always convert to a Value")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_matches_serde_json_for_strings_and_values() {
        let value = serde_json::json!({"a": [1, 2.5, "x\"y"], "b": null});
        let mut buf = b"data: ".to_vec();
        write(&mut buf, &value);
        write(&mut buf, "tok\n");
        let mut expected = b"data: ".to_vec();
        expected.extend(serde_json::to_vec(&value).unwrap());
        expected.extend(serde_json::to_vec("tok\n").unwrap());
        assert_eq!(buf, expected);
        assert_eq!(to_vec(&value), serde_json::to_vec(&value).unwrap());
        assert_eq!(to_value(&value), value);
    }
}
