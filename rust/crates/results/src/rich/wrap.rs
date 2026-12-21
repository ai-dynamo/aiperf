// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Word-wrap break positions (rich).

use crate::rich::cells::{cell_len, chop_cells};
use crate::rich::pystr::char_len;
use aiperf_core::cpython_compat::repr::is_python_whitespace;

/// `(start, end, word)` code-point spans matching `\s*\S+\s*` from the start
/// of `text`, back to back (`rich._wrap.words`).
///
/// The text is walked once with a peekable cursor over `char_indices`, so no
/// index vector has to be materialized for the scan.
fn words(text: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let mut chars = text.char_indices().peekable();
    // Code-point index and byte offset of the next unconsumed character.
    let mut index = 0usize;
    let mut offset = 0usize;
    loop {
        let start = index;
        let begin = offset;
        while let Some((char_offset, c)) = chars.peek().copied() {
            if !is_python_whitespace(c) {
                break;
            }
            chars.next();
            offset = char_offset + c.len_utf8();
            index += 1;
        }
        let word_start = index;
        while let Some((char_offset, c)) = chars.peek().copied() {
            if is_python_whitespace(c) {
                break;
            }
            chars.next();
            offset = char_offset + c.len_utf8();
            index += 1;
        }
        if index == word_start {
            return out;
        }
        while let Some((char_offset, c)) = chars.peek().copied() {
            if !is_python_whitespace(c) {
                break;
            }
            chars.next();
            offset = char_offset + c.len_utf8();
            index += 1;
        }
        // `offset` is the byte offset of the next unconsumed character, or the
        // text's length once every character has been consumed — exactly the
        // end of the trailing whitespace run.
        out.push((start, index, &text[begin..offset]));
    }
}

/// Code-point offsets at which to break `text` so each line fits in `width`
/// cells (`rich._wrap.divide_line`). With `fold`, words longer than `width`
/// are chopped across lines; otherwise they overflow (and are cropped later).
#[must_use]
pub fn divide_line(text: &str, width: i64, fold: bool) -> Vec<usize> {
    let mut break_positions: Vec<usize> = Vec::new();
    let mut cell_offset: i64 = 0;
    for (start, _end, word) in words(text) {
        let mut start = start;
        let word_length = cell_len(crate::rich::pystr::rstrip(word)) as i64;
        let remaining_space = width - cell_offset;
        if remaining_space >= word_length {
            cell_offset += cell_len(word) as i64;
        } else if word_length > width {
            if fold {
                let folded = chop_cells(word, width.max(0) as usize);
                let count = folded.len();
                for (index, line) in folded.iter().enumerate() {
                    if start != 0 {
                        break_positions.push(start);
                    }
                    if index + 1 == count {
                        cell_offset = cell_len(line) as i64;
                    } else {
                        start += char_len(line);
                    }
                }
            } else {
                if start != 0 {
                    break_positions.push(start);
                }
                cell_offset = cell_len(word) as i64;
            }
        } else if cell_offset != 0 && start != 0 {
            break_positions.push(start);
            cell_offset = cell_len(word) as i64;
        }
    }
    break_positions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breaks_like_rich() {
        // Oracle: rich._wrap.divide_line(text, width, fold)
        assert_eq!(divide_line("hello world foo", 11, true), [12]);
        assert_eq!(divide_line("abcdefghij", 4, true), [4, 8]);
        assert_eq!(divide_line("abcdefghij", 4, false), Vec::<usize>::new());
        assert_eq!(divide_line("  lead x", 3, true), [3, 6]);
    }
}
