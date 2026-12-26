//! Damerau edit-distance-1 neighbour and slip enumeration for vocabulary hygiene.

use std::ops::RangeInclusive;

const ASCII_LOWER: RangeInclusive<char> = 'a'..='z';

/// Visit Damerau edit-distance-1 neighbours of `word` that look like typing slips
/// (excluding edits at the final character, non-transposition first-character edits,
/// and edits touching apostrophes).
pub fn for_each_neighbour(
    word: &str,
    chars: &mut Vec<char>,
    buf: &mut String,
    mut visit: impl FnMut(&str),
) {
    chars.clear();
    chars.extend(word.chars());
    let len = chars.len();
    let emit = |buf: &mut String, parts: &[&[char]], callback: &mut dyn FnMut(&str)| {
        buf.clear();
        for part in parts {
            buf.extend(part.iter());
        }
        callback(buf);
    };

    for idx in 0..len.saturating_sub(1) {
        let Some(&curr) = chars.get(idx) else {
            continue;
        };
        let Some(&next) = chars.get(idx.saturating_add(1)) else {
            continue;
        };
        let prefix = chars.get(..idx).unwrap_or(&[]);
        if idx > 0 && curr != '\'' {
            let tail = chars.get(idx.saturating_add(1)..).unwrap_or(&[]);
            emit(buf, &[prefix, tail], &mut visit);
        }
        if curr != next && curr != '\'' && next != '\'' {
            let tail = chars.get(idx.saturating_add(2)..).unwrap_or(&[]);
            emit(buf, &[prefix, &[next, curr], tail], &mut visit);
        }
    }

    for idx in 1..len.saturating_sub(1) {
        let Some(&curr) = chars.get(idx) else {
            continue;
        };
        if curr == '\'' {
            continue;
        }
        let prefix = chars.get(..idx).unwrap_or(&[]);
        let tail = chars.get(idx.saturating_add(1)..).unwrap_or(&[]);
        for letter in ASCII_LOWER {
            if letter != curr {
                emit(buf, &[prefix, &[letter], tail], &mut visit);
            }
        }
    }

    for idx in 1..len {
        let prefix = chars.get(..idx).unwrap_or(&[]);
        let tail = chars.get(idx..).unwrap_or(&[]);
        for letter in ASCII_LOWER {
            emit(buf, &[prefix, &[letter], tail], &mut visit);
        }
    }
}

/// Visit symmetric unmistakable typing slips: adjacent transpositions and inner
/// doubled/undoubled letters.
pub fn for_each_slip(
    word: &str,
    chars: &mut Vec<char>,
    buf: &mut String,
    mut visit: impl FnMut(&str),
) {
    chars.clear();
    chars.extend(word.chars());
    let len = chars.len();
    let mut emit = |parts: &[&[char]]| {
        buf.clear();
        for part in parts {
            buf.extend(part.iter());
        }
        visit(buf);
    };

    for idx in 0..len.saturating_sub(1) {
        let Some(&curr) = chars.get(idx) else {
            continue;
        };
        let Some(&next) = chars.get(idx.saturating_add(1)) else {
            continue;
        };
        let prefix = chars.get(..idx).unwrap_or(&[]);
        if curr != next && curr != '\'' && next != '\'' {
            let tail = chars.get(idx.saturating_add(2)..).unwrap_or(&[]);
            emit(&[prefix, &[next, curr], tail]);
        }
        if curr == next && idx > 0 && idx.saturating_add(2) < len {
            let tail = chars.get(idx.saturating_add(1)..).unwrap_or(&[]);
            emit(&[prefix, tail]);
        }
    }

    for idx in 1..len.saturating_sub(1) {
        let Some(&curr) = chars.get(idx) else {
            continue;
        };
        if curr != '\'' {
            let up_to = chars.get(..=idx).unwrap_or(&[]);
            let from = chars.get(idx..).unwrap_or(&[]);
            emit(&[up_to, from]);
        }
    }
}
