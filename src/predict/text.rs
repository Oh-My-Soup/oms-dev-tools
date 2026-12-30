//! Left-context extraction shared between n-gram learning and query completion.

use crate::predict::{limits::MAX_MODEL_WORD_BYTES, prose::is_letter};

/// Sentence/line start pseudo-word.
pub const BOS: &str = "<s>";

/// Maximum characters walked backward across a gap between words.
const MAX_GAP_CHARS: usize = 64;

/// Maximum trailing UTF-8 bytes required to extract two bounded left-context words,
/// their intervening gaps, and each word's preceding boundary character.
pub(crate) const fn context_tail_bytes(max_word_bytes: usize) -> usize {
    let max_gap_bytes = MAX_GAP_CHARS.saturating_mul(4);
    let max_word_with_boundary = max_word_bytes.saturating_add(4);
    max_gap_bytes
        .saturating_mul(2)
        .saturating_add(max_word_with_boundary.saturating_mul(2))
        .saturating_add(8)
}

/// One side of a left context window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextSlot {
    /// Code, digits, or markup broke the prose chain.
    None,
    /// Sentence or line start boundary.
    Bos,
    /// Lowercased prose word written into the caller buffer.
    Word,
}

/// Immediate two-word left context (`prev_prev` then `prev`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeftContext {
    pub prev_prev: ContextSlot,
    pub prev: ContextSlot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GapKind {
    Join,
    Stop,
    Break,
}

fn is_word_code(ch: char) -> bool {
    ch == '\'' || is_letter(ch)
}

const fn is_soft_wrap(ch: char) -> bool {
    matches!(
        ch,
        '(' | ')' | '"' | '*' | '\u{201C}' | '\u{201D}' | '\u{2018}' | '\u{2019}'
    )
}

fn classify_gap(gap: &str) -> GapKind {
    let mut kind = GapKind::Join;
    for ch in gap.chars() {
        match ch {
            ' ' | '\t' | ',' | ';' | '-' | '\u{2013}' | '\u{2014}' => {}
            '\n' | '.' | '!' | '?' | ':' => kind = GapKind::Stop,
            wrap if is_soft_wrap(wrap) => {}
            _ => return GapKind::Break,
        }
    }
    kind
}

fn gap_start(text: &str, end: usize) -> usize {
    let mut pos = end;
    let Some(prefix) = text.get(..end) else {
        return end;
    };
    for (steps, (idx, ch)) in prefix.char_indices().rev().enumerate() {
        if steps >= MAX_GAP_CHARS || is_word_code(ch) {
            break;
        }
        pos = idx;
    }
    pos
}

fn word_ending_at_bounded(
    text: &str,
    end: usize,
    truncated_start: bool,
    max_word_bytes: usize,
    out: &mut String,
) -> Option<usize> {
    let prefix = text.get(..end)?;
    let mut start = end;
    for (idx, ch) in prefix.char_indices().rev() {
        if !is_word_code(ch) {
            break;
        }
        if end.saturating_sub(idx) > max_word_bytes {
            return None;
        }
        start = idx;
    }
    if start == end || (start == 0 && truncated_start) {
        return None;
    }
    if let Some(before) = text.get(..start).and_then(|head| head.chars().next_back()) {
        if !(matches!(before, ' ' | '\t' | '\n' | '-') || is_soft_wrap(before)) {
            return None;
        }
    }
    let word = text.get(start..end)?;
    if word.as_bytes().windows(2).any(|pair| {
        pair.first().is_some_and(u8::is_ascii_lowercase)
            && pair.get(1).is_some_and(u8::is_ascii_uppercase)
    }) {
        return None;
    }
    out.clear();
    for ch in word.chars() {
        out.extend(ch.to_lowercase());
        if out.len() > max_word_bytes {
            out.clear();
            return None;
        }
    }
    Some(start)
}

/// Extract the left context immediately preceding byte offset `end` in `text`.
pub fn context_before(
    text: &str,
    end: usize,
    prev_prev_buf: &mut String,
    prev_buf: &mut String,
) -> LeftContext {
    context_before_bounded(
        text,
        end,
        false,
        MAX_MODEL_WORD_BYTES,
        prev_prev_buf,
        prev_buf,
    )
}

/// Extract bounded left context preceding `end` in `text`, respecting `max_word_bytes`
/// and refusing to synthesize `Bos` when `truncated_start` indicates `text` was sliced
/// from a larger prompt.
pub(crate) fn context_before_bounded(
    text: &str,
    end: usize,
    truncated_start: bool,
    max_word_bytes: usize,
    prev_prev_buf: &mut String,
    prev_buf: &mut String,
) -> LeftContext {
    let gap_one = gap_start(text, end);
    if gap_one == 0 {
        let prev = if truncated_start {
            match classify_gap(text.get(..end).unwrap_or("")) {
                GapKind::Stop => ContextSlot::Bos,
                GapKind::Join | GapKind::Break => ContextSlot::None,
            }
        } else {
            ContextSlot::Bos
        };
        return LeftContext {
            prev_prev: ContextSlot::None,
            prev,
        };
    }
    let Some(gap_one_str) = text.get(gap_one..end) else {
        return LeftContext {
            prev_prev: ContextSlot::None,
            prev: ContextSlot::None,
        };
    };
    match classify_gap(gap_one_str) {
        GapKind::Break => {
            return LeftContext {
                prev_prev: ContextSlot::None,
                prev: ContextSlot::None,
            };
        }
        GapKind::Stop => {
            return LeftContext {
                prev_prev: ContextSlot::None,
                prev: ContextSlot::Bos,
            };
        }
        GapKind::Join => {}
    }

    let Some(prev_start) =
        word_ending_at_bounded(text, gap_one, truncated_start, max_word_bytes, prev_buf)
    else {
        return LeftContext {
            prev_prev: ContextSlot::None,
            prev: ContextSlot::None,
        };
    };
    let gap_two = gap_start(text, prev_start);
    if gap_two == 0 {
        let prev_prev = if truncated_start {
            match classify_gap(text.get(..prev_start).unwrap_or("")) {
                GapKind::Stop => ContextSlot::Bos,
                GapKind::Join | GapKind::Break => ContextSlot::None,
            }
        } else {
            ContextSlot::Bos
        };
        return LeftContext {
            prev_prev,
            prev: ContextSlot::Word,
        };
    }
    let Some(gap_two_str) = text.get(gap_two..prev_start) else {
        return LeftContext {
            prev_prev: ContextSlot::None,
            prev: ContextSlot::Word,
        };
    };
    match classify_gap(gap_two_str) {
        GapKind::Break => LeftContext {
            prev_prev: ContextSlot::None,
            prev: ContextSlot::Word,
        },
        GapKind::Stop => LeftContext {
            prev_prev: ContextSlot::Bos,
            prev: ContextSlot::Word,
        },
        GapKind::Join => {
            let prev_prev_slot = if word_ending_at_bounded(
                text,
                gap_two,
                truncated_start,
                max_word_bytes,
                prev_prev_buf,
            )
            .is_some()
            {
                ContextSlot::Word
            } else {
                ContextSlot::None
            };
            LeftContext {
                prev_prev: prev_prev_slot,
                prev: ContextSlot::Word,
            }
        }
    }
}

/// Lowercase `text` into `out`.
pub fn lowercase_into(text: &str, out: &mut String) {
    out.clear();
    for ch in text.chars() {
        out.extend(ch.to_lowercase());
    }
}

/// Compute the case tail of `surface`: first character lowercased, remainder verbatim.
pub fn case_tail_into(surface: &str, out: &mut String) {
    out.clear();
    let mut chars = surface.chars();
    if let Some(first) = chars.next() {
        out.extend(first.to_lowercase());
        out.push_str(chars.as_str());
    }
}
