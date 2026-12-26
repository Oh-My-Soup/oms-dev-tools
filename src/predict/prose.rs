//! Prose gating shared across word prediction engines.
//!
//! Filters out fenced code blocks, inline code spans, HTML/XML tags, camelCase
//! identifiers, numeric tokens, and slash commands while preserving exact UTF-8
//! byte offsets so learning and completion observe identical prose boundaries.

use std::borrow::Cow;

use crate::num::usize_to_f64;

/// Prompts longer than this (UTF-16 code units) receive no completion.
const MAX_BUFFER_UTF16: usize = 20_000;

/// Lines longer than this (UTF-16 code units) receive no completion.
const MAX_LINE_UTF16: usize = 1_000;

/// Characters indicating a token is code rather than natural prose.
const CODEISH_CHARS: &[char] = &['\\', '/', '@', '_', '=', ':', '{', '}', '[', ']', '<', '>'];

/// One completable prose word inside a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProseWord {
    /// Start byte offset in the source UTF-8 prompt.
    pub start: usize,
    /// Exclusive end byte offset in the source UTF-8 prompt.
    pub end: usize,
}

/// Matches JavaScript `\s` whitespace stripped by `String.prototype.trim`.
pub const fn is_js_space(ch: char) -> bool {
    matches!(
        ch,
        '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r' | ' ' | '\u{A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

/// Matches Unicode letters or combining marks (`[\p{L}\p{M}]`).
pub fn is_letter(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    ch.is_alphabetic() || is_combining_mark(ch)
}

/// Matches characters allowed inside a completable prose word (`[\p{L}\p{M}']`).
pub fn is_word_char(ch: char) -> bool {
    ch == '\'' || is_letter(ch)
}

const fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{0483}'..='\u{0489}'
            | '\u{0591}'..='\u{05BD}'
            | '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{065F}'
            | '\u{0900}'..='\u{0903}'
            | '\u{093A}'..='\u{094F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{302A}'..='\u{302F}'
            | '\u{3099}'..='\u{309A}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn utf16_len(text: &str) -> usize {
    text.chars().map(char::len_utf16).sum()
}

fn is_blank(text: &str) -> bool {
    text.chars().all(is_js_space)
}

fn fence_open(line: &[u8]) -> Option<(usize, usize)> {
    let indent = line
        .iter()
        .take(4)
        .take_while(|&&byte| byte == b' ')
        .count();
    if indent > 3 {
        return None;
    }
    let rest = line.get(indent..)?;
    let first = *rest.first()?;
    if first != b'`' && first != b'~' {
        return None;
    }
    let marker = rest.iter().take_while(|&&byte| byte == first).count();
    (marker >= 3).then_some((indent, marker))
}

fn tag_name_end(text: &[u8], start: usize) -> Option<usize> {
    if !text.get(start).is_some_and(u8::is_ascii_alphabetic) {
        return None;
    }
    let mut end = start.saturating_add(1);
    while text
        .get(end)
        .is_some_and(|&byte| byte.is_ascii_alphanumeric() || byte == b'-')
    {
        end = end.saturating_add(1);
    }
    Some(end)
}

fn backtick_run_end(text: &[u8], mut cursor: usize) -> usize {
    while text.get(cursor) == Some(&b'`') {
        cursor = cursor.saturating_add(1);
    }
    cursor
}

fn find_backtick_close(text: &[u8], from: usize, run: usize, masked: &[bool]) -> Option<usize> {
    let mut cursor = from;
    while cursor < text.len() {
        if masked.get(cursor).copied().unwrap_or(false) {
            cursor = cursor.saturating_add(1);
        } else if text.get(cursor) == Some(&b'`') {
            let end = backtick_run_end(text, cursor);
            if end.saturating_sub(cursor) == run {
                return Some(end);
            }
            cursor = end;
        } else {
            cursor = cursor.saturating_add(1);
        }
    }
    None
}

fn find_tag_end(text: &[u8], from: usize) -> Option<usize> {
    let mut quote = 0u8;
    for (idx, &byte) in text.iter().enumerate().skip(from) {
        if quote != 0 {
            if byte == quote {
                quote = 0;
            }
            continue;
        }
        match byte {
            b'"' | b'\'' => quote = byte,
            b'>' => return Some(idx),
            b'<' => return None,
            _ => {}
        }
    }
    None
}

fn find_matching_close(text: &[u8], start: usize, name: &[u8], masked: &[bool]) -> Option<usize> {
    let mut depth = 1usize;
    let mut cursor = start;
    while cursor < text.len() {
        if masked.get(cursor).copied().unwrap_or(false) || text.get(cursor) != Some(&b'<') {
            cursor = cursor.saturating_add(1);
            continue;
        }
        let mut inner = cursor.saturating_add(1);
        let closing = text.get(inner) == Some(&b'/');
        if closing {
            inner = inner.saturating_add(1);
        }
        let Some(name_end) = tag_name_end(text, inner) else {
            cursor = cursor.saturating_add(1);
            continue;
        };
        let Some(gt_idx) = find_tag_end(text, name_end) else {
            cursor = cursor.saturating_add(1);
            continue;
        };
        if text
            .get(inner..name_end)
            .is_some_and(|slice| slice.eq_ignore_ascii_case(name))
        {
            if closing {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(gt_idx.saturating_add(1));
                }
            } else if gt_idx > 0 && text.get(gt_idx.saturating_sub(1)) != Some(&b'/') {
                depth = depth.saturating_add(1);
            }
        }
        cursor = gt_idx.saturating_add(1);
    }
    None
}

fn fill_mask(masked: &mut [bool], start: usize, end: usize) {
    if let Some(slice) = masked.get_mut(start..end) {
        slice.fill(true);
    }
}

fn mask_tag_at(text: &[u8], start: usize, masked: &mut [bool]) -> usize {
    let total = text.len();
    if text
        .get(start..)
        .is_some_and(|slice| slice.starts_with(b"<!--"))
    {
        let search_from = start.saturating_add(4);
        let stop = text
            .get(search_from..)
            .and_then(|slice| slice.windows(3).position(|win| win == b"-->"))
            .map_or(total, |pos| {
                search_from.saturating_add(pos).saturating_add(3)
            });
        fill_mask(masked, start, stop);
        return stop;
    }
    let mut cursor = start.saturating_add(1);
    let closing = text.get(cursor) == Some(&b'/');
    if closing {
        cursor = cursor.saturating_add(1);
    }
    let Some(name_end) = tag_name_end(text, cursor) else {
        return start;
    };
    let Some(gt_idx) = find_tag_end(text, name_end) else {
        return start;
    };
    let tag_end = gt_idx.saturating_add(1);
    fill_mask(masked, start, tag_end);
    if closing || (gt_idx > 0 && text.get(gt_idx.saturating_sub(1)) == Some(&b'/')) {
        return tag_end;
    }
    let Some(tag_name) = text.get(cursor..name_end) else {
        return tag_end;
    };
    let Some(close_end) = find_matching_close(text, tag_end, tag_name, masked) else {
        return tag_end;
    };
    fill_mask(masked, tag_end, close_end);
    close_end
}

/// Return a copy of `text` with fenced code blocks, inline code spans, and HTML/XML tags
/// replaced by ASCII spaces (preserving newlines and exact UTF-8 byte offsets).
pub fn mask_non_prose(text: &str) -> Cow<'_, str> {
    if !text.contains('`') && !text.contains('<') && !text.contains("~~~") {
        return Cow::Borrowed(text);
    }
    let bytes = text.as_bytes();
    let total = bytes.len();
    let mut masked = vec![false; total];

    let mut fence_char = 0u8;
    let mut fence_len = 0usize;
    let mut line_start = 0usize;
    loop {
        let nl = bytes
            .get(line_start..)
            .and_then(|slice| slice.iter().position(|&byte| byte == b'\n'))
            .map_or(total, |pos| line_start.saturating_add(pos));
        let line = bytes.get(line_start..nl).unwrap_or(&[]);
        let open = fence_open(line);
        if fence_char != 0 {
            fill_mask(&mut masked, line_start, nl);
            if let Some((indent, marker)) = open {
                let tail_start = line_start.saturating_add(indent).saturating_add(marker);
                let tail_blank = text.get(tail_start..nl).is_some_and(is_blank);
                if line.get(indent) == Some(&fence_char) && marker >= fence_len && tail_blank {
                    fence_char = 0;
                    fence_len = 0;
                }
            }
        } else if let Some((indent, marker)) = open {
            let ch = line.get(indent).copied().unwrap_or(0);
            let info_start = indent.saturating_add(marker);
            let info_has_tick = ch == b'`'
                && line
                    .get(info_start..)
                    .is_some_and(|rest| rest.contains(&b'`'));
            if !info_has_tick {
                fence_char = ch;
                fence_len = marker;
                fill_mask(&mut masked, line_start, nl);
            }
        }
        if nl == total {
            break;
        }
        line_start = nl.saturating_add(1);
    }

    let mut idx = 0usize;
    while idx < total {
        if masked.get(idx).copied().unwrap_or(false) {
            idx = idx.saturating_add(1);
            continue;
        }
        match bytes.get(idx).copied() {
            Some(b'`') => {
                let run_end = backtick_run_end(bytes, idx);
                let run_len = run_end.saturating_sub(idx);
                if let Some(close_end) = find_backtick_close(bytes, run_end, run_len, &masked) {
                    fill_mask(&mut masked, idx, close_end);
                    idx = close_end;
                } else {
                    idx = run_end;
                }
            }
            Some(b'<') => {
                let end = mask_tag_at(bytes, idx, &mut masked);
                idx = if end > idx {
                    end
                } else {
                    idx.saturating_add(1)
                };
            }
            _ => idx = idx.saturating_add(1),
        }
    }

    let mut out = bytes.to_vec();
    for (byte, &hidden) in out.iter_mut().zip(&masked) {
        if hidden && *byte != b'\n' {
            *byte = b' ';
        }
    }
    Cow::Owned(String::from_utf8_lossy(&out).into_owned())
}

/// Share of non-whitespace UTF-16 code units that survive [`mask_non_prose`] (`0.0` for blank text).
pub fn prose_fraction(text: &str) -> f64 {
    let masked = mask_non_prose(text);
    let masked_bytes = masked.as_bytes();
    let mut total = 0usize;
    let mut prose = 0usize;
    for (offset, ch) in text.char_indices() {
        if is_js_space(ch) {
            continue;
        }
        let units = ch.len_utf16();
        total = total.saturating_add(units);
        let end = offset.saturating_add(ch.len_utf8());
        let hidden = masked_bytes
            .get(offset..end)
            .is_some_and(|slice| slice.iter().all(|&byte| byte == b' '));
        if !hidden {
            prose = prose.saturating_add(units);
        }
    }
    if total == 0 {
        0.0
    } else {
        usize_to_f64(prose) / usize_to_f64(total)
    }
}

fn looks_typed(prompt: &str, max_utf16: usize) -> bool {
    let len = utf16_len(prompt);
    if !(8..=max_utf16).contains(&len) {
        return false;
    }
    let mut lines = 0usize;
    for line in prompt.split('\n') {
        lines = lines.saturating_add(1);
        if lines > 25 || utf16_len(line) > 600 {
            return false;
        }
    }
    if prompt.trim_start_matches(is_js_space).starts_with('/') {
        return false;
    }
    prose_fraction(prompt) >= 0.6
}

/// Returns `true` when `prompt` matches the typed-prompt heuristic (8..=1500 UTF-16 units,
/// <= 25 lines, <= 600 units/line, not a slash command, >= 60% prose).
pub fn is_typed_like(prompt: &str) -> bool {
    looks_typed(prompt, 1_500)
}

/// Returns `true` when `prompt` is learnable prose (up to 5,000 UTF-16 units).
pub fn is_learnable(prompt: &str) -> bool {
    looks_typed(prompt, 5_000)
}

fn word_spans(line: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut chars = line.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        if !is_word_char(ch) {
            continue;
        }
        let mut end = line.len();
        while let Some(&(pos, next_ch)) = chars.peek() {
            if !is_word_char(next_ch) {
                end = pos;
                break;
            }
            chars.next();
        }
        spans.push((start, end));
    }
    spans
}

fn is_prose_word(line: &str, masked_line: &str, start: usize, end: usize) -> bool {
    let Some(masked_word) = masked_line.get(start..end) else {
        return false;
    };
    if is_blank(masked_word) {
        return false;
    }
    let token_start = line
        .get(..start)
        .and_then(|prefix| {
            prefix
                .char_indices()
                .rev()
                .find(|&(_, ch)| is_js_space(ch))
                .map(|(at, ch)| at.saturating_add(ch.len_utf8()))
        })
        .unwrap_or(0);
    let token_end = line
        .get(end..)
        .and_then(|suffix| suffix.find(is_js_space))
        .map_or(line.len(), |pos| end.saturating_add(pos));
    let Some(token) = line.get(token_start..token_end) else {
        return false;
    };
    let mut previous_lower = false;
    for ch in token.chars() {
        if CODEISH_CHARS.contains(&ch) || ch.is_ascii_digit() {
            return false;
        }
        if previous_lower && ch.is_uppercase() {
            return false;
        }
        previous_lower = ch.is_lowercase();
    }
    !line.trim_start_matches(is_js_space).starts_with('/')
        && !line.starts_with("->")
        && !line.starts_with("=>")
}

/// Extract every completable prose word of `prompt` obeying buffer, line, and markdown gates.
pub fn prose_words(prompt: &str) -> Vec<ProseWord> {
    let mut out = Vec::new();
    if utf16_len(prompt) > MAX_BUFFER_UTF16 {
        return out;
    }
    let full_mask = mask_non_prose(prompt);
    let mut line_start = 0usize;
    for line in prompt.split('\n') {
        if utf16_len(line) <= MAX_LINE_UTF16 {
            let masked_line = mask_non_prose(line);
            for (start, end) in word_spans(line) {
                if !is_prose_word(line, &masked_line, start, end) {
                    continue;
                }
                let abs_start = line_start.saturating_add(start);
                let abs_end = line_start.saturating_add(end);
                let full_masked = full_mask.get(abs_start..abs_end).is_none_or(is_blank);
                if full_masked {
                    continue;
                }
                out.push(ProseWord {
                    start: abs_start,
                    end: abs_end,
                });
            }
        }
        line_start = line_start.saturating_add(line.len()).saturating_add(1);
    }
    out
}
