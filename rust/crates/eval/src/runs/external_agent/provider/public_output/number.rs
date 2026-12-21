// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed finite-decimal conversion, not a JSON/framing parser. Consume the whole
//! field with bounded precision state, including arbitrarily long exponents,
//! whitespace and zero runs. Unsupported/nonfinite values remain unavailable.

use std::io::{self, BufReader, Read};

struct Cursor<R> {
    reader: BufReader<R>,
    look: Option<u8>,
    eof: bool,
}
impl<R: Read> Cursor<R> {
    fn peek(&mut self) -> io::Result<Option<u8>> {
        if self.look.is_none() && !self.eof {
            let mut byte = [0];
            if self.reader.read(&mut byte)? == 0 {
                self.eof = true;
            } else {
                self.look = Some(byte[0]);
            }
        }
        Ok(self.look)
    }
    fn take(&mut self) {
        self.look = None;
    }
    fn whitespace(&mut self) -> io::Result<()> {
        while self.peek()?.is_some_and(|byte| byte.is_ascii_whitespace()) {
            self.take();
        }
        Ok(())
    }
}

pub(super) fn finite_decimal(reader: impl Read) -> io::Result<Option<f64>> {
    let mut input = Cursor {
        reader: BufReader::new(reader),
        look: None,
        eof: false,
    };
    input.whitespace()?;
    let negative = input.peek()? == Some(b'-');
    if matches!(input.peek()?, Some(b'+' | b'-')) {
        input.take();
    }
    // A binary64 midpoint is dyadic with denominator at most 2^1075;
    // its terminating decimal has fewer than 2048 significant digits. Retain
    // that conservative precision plus a sticky nonzero tail. This is not an
    // input limit: every digit is consumed, and std's converter does rounding.
    const PRECISION: usize = 2048;
    let mut digits = Vec::with_capacity(PRECISION + 1);
    let mut significant = 0_u64;
    let mut fractional = 0_u64;
    let mut has_digit = false;
    let mut has_point = false;
    let mut prior_digit = false;
    let mut sticky = false;
    loop {
        match input.peek()? {
            Some(byte @ b'0'..=b'9') => {
                input.take();
                has_digit = true;
                prior_digit = true;
                if has_point {
                    fractional += 1;
                }
                if byte != b'0' || significant != 0 {
                    significant += 1;
                    if digits.len() < PRECISION {
                        digits.push(byte);
                    } else {
                        sticky |= byte != b'0';
                    }
                }
            }
            Some(b'.') if !has_point => {
                input.take();
                has_point = true;
                prior_digit = false;
            }
            Some(b'_') if prior_digit => {
                input.take();
                prior_digit = false;
                if !matches!(input.peek()?, Some(b'0'..=b'9')) {
                    return Ok(None);
                }
            }
            _ => break,
        }
    }
    if !has_digit {
        return Ok(None);
    }
    let mut exponent = 0_i128;
    let mut exponent_negative = false;
    if matches!(input.peek()?, Some(b'e' | b'E')) {
        input.take();
        exponent_negative = input.peek()? == Some(b'-');
        if matches!(input.peek()?, Some(b'+' | b'-')) {
            input.take();
        }
        let mut has_exponent_digit = false;
        let mut prior_digit = false;
        loop {
            match input.peek()? {
                Some(byte @ b'0'..=b'9') => {
                    input.take();
                    has_exponent_digit = true;
                    prior_digit = true;
                    exponent = exponent
                        .saturating_mul(10)
                        .saturating_add(i128::from(byte - b'0'));
                }
                Some(b'_') if prior_digit => {
                    input.take();
                    prior_digit = false;
                    if !matches!(input.peek()?, Some(b'0'..=b'9')) {
                        return Ok(None);
                    }
                }
                _ => break,
            }
        }
        if !has_exponent_digit {
            return Ok(None);
        }
    }
    input.whitespace()?;
    if input.peek()?.is_some() {
        return Ok(None);
    }
    if significant == 0 {
        return Ok(Some(if negative { -0.0 } else { 0.0 }));
    }
    if exponent_negative {
        exponent = -exponent;
    }
    exponent = exponent
        .saturating_sub(i128::from(fractional))
        .saturating_add(i128::from(significant - digits.len() as u64));
    if sticky {
        digits.push(b'1');
        exponent = exponent.saturating_sub(1);
    }
    let mut canonical = String::with_capacity(PRECISION + 48);
    if negative {
        canonical.push('-');
    }
    // Only ASCII digits, never private text or a token-sized allocation.
    for digit in digits {
        canonical.push(char::from(digit));
    }
    canonical.push('e');
    canonical.push_str(&exponent.to_string());
    Ok(canonical
        .parse::<f64>()
        .ok()
        .filter(|number| number.is_finite()))
}
