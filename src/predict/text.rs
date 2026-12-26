//! Left-context extraction shared between n-gram learning and query completion.

use crate::predict::prose::is_letter;

/// Sentence/line start pseudo-word.
pub const BOS: &str = "<s>";

/// Maximum characters walked backward across a gap between words.
const MAX_GAP_CHARS: usize = 64;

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

fn word_ending_at(text: &str, end: usize, out: &mut String) -> Option<usize> {
    let prefix = text.get(..end)?;
    let mut start = end;
    for (idx, ch) in prefix.char_indices().rev() {
        if !is_word_code(ch) {
            break;
        }
        start = idx;
    }
    if start == end {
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
    let gap_one = gap_start(text, end);
    if gap_one == 0 {
        return LeftContext {
            prev_prev: ContextSlot::None,
            prev: ContextSlot::Bos,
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

    let Some(prev_start) = word_ending_at(text, gap_one, prev_buf) else {
        return LeftContext {
            prev_prev: ContextSlot::None,
            prev: ContextSlot::None,
        };
    };
    let gap_two = gap_start(text, prev_start);
    if gap_two == 0 {
        return LeftContext {
            prev_prev: ContextSlot::Bos,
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
            let prev_prev_slot = if word_ending_at(text, gap_two, prev_prev_buf).is_some() {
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
