//! Damerau edit-distance-1 neighbour and slip enumeration for vocabulary hygiene.

use std::ops::RangeInclusive;

use crate::predict::model::{
    HYGIENE_MIN_CHARS, LearnScratch, NONE, NgramModel, SHADOWED, TRUSTED, WATCH,
};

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

impl NgramModel {
    /// Recompute vocabulary hygiene flags after restoring a snapshot.
    pub fn sweep_hygiene(&mut self) {
        for flag in &mut self.flags {
            *flag &= TRUSTED;
        }
        if !self.params.canonicalize {
            return;
        }
        for idx in 0..self.vocab.len() {
            if let Ok(id) = u32::try_from(idx) {
                if !self.trusted(id)
                    && self.raw.get(idx).copied().unwrap_or(0) > 0
                    && self.vocab.word(id).chars().count() >= HYGIENE_MIN_CHARS
                {
                    self.refresh_shadow(id);
                }
            }
        }
    }

    pub(crate) fn link_slips(&mut self, id: u32) {
        let word_chars = self.vocab.word(id).chars().count();
        if word_chars.saturating_add(1) < HYGIENE_MIN_CHARS {
            return;
        }
        let is_trusted = self.trusted(id);
        if !is_trusted && word_chars < HYGIENE_MIN_CHARS {
            return;
        }
        let mut found = std::mem::take(&mut self.scratch.found);
        found.clear();
        self.collect_slips(id, &mut found);
        for &other in &found {
            if is_trusted {
                if !self.trusted(other)
                    && self.vocab.word(other).chars().count() >= HYGIENE_MIN_CHARS
                {
                    if let Ok(idx) = usize::try_from(id) {
                        if let Some(flag) = self.flags.get_mut(idx) {
                            *flag |= WATCH;
                        }
                    }
                }
            } else if self.trusted(other) {
                if let Ok(other_idx) = usize::try_from(other) {
                    if let Some(flag) = self.flags.get_mut(other_idx) {
                        *flag |= WATCH;
                    }
                }
            }
        }
        self.scratch.found = found;
    }

    fn collect_slips(&mut self, id: u32, out: &mut Vec<u32>) {
        let LearnScratch {
            chars, buf, word, ..
        } = &mut self.scratch;
        word.clear();
        word.push_str(self.vocab.word(id));
        let vocab = &self.vocab;
        for_each_slip(word, chars, buf, |candidate| {
            if let Some(other) = vocab.find(candidate) {
                if !out.contains(&other) {
                    out.push(other);
                }
            }
        });
    }

    fn refresh_shadow(&mut self, id: u32) {
        let mut found = std::mem::take(&mut self.scratch.found);
        found.clear();
        self.collect_slips(id, &mut found);
        let raw_count = usize::try_from(id)
            .ok()
            .and_then(|idx| self.raw.get(idx))
            .copied()
            .unwrap_or(0);
        let floor = (f64::from(raw_count) / 3.0).max(3.0);
        let hit = found.iter().any(|&other| {
            let other_raw = usize::try_from(other)
                .ok()
                .and_then(|idx| self.raw.get(idx))
                .copied()
                .unwrap_or(0);
            self.trusted(other) && f64::from(other_raw) >= floor
        });
        for &other in &found {
            if self.trusted(other) {
                if let Ok(other_idx) = usize::try_from(other) {
                    if let Some(flag) = self.flags.get_mut(other_idx) {
                        *flag |= WATCH;
                    }
                }
            }
        }
        self.scratch.found = found;
        if let Ok(idx) = usize::try_from(id) {
            if let Some(flag) = self.flags.get_mut(idx) {
                if hit {
                    *flag |= SHADOWED;
                } else {
                    *flag &= !SHADOWED;
                }
            }
        }
    }

    pub(crate) fn touch_hygiene(&mut self, id: u32) {
        if !self.params.canonicalize {
            return;
        }
        let flag = usize::try_from(id)
            .ok()
            .and_then(|idx| self.flags.get(idx))
            .copied()
            .unwrap_or(0);
        if flag & TRUSTED == 0 {
            if self.vocab.word(id).chars().count() >= HYGIENE_MIN_CHARS {
                self.refresh_shadow(id);
            }
            return;
        }
        if flag & WATCH == 0 {
            return;
        }
        let mut found = std::mem::take(&mut self.scratch.found);
        found.clear();
        self.collect_slips(id, &mut found);
        let neighbours: Vec<u32> = found
            .iter()
            .copied()
            .filter(|&other| {
                let other_raw = usize::try_from(other)
                    .ok()
                    .and_then(|idx| self.raw.get(idx))
                    .copied()
                    .unwrap_or(0);
                !self.trusted(other)
                    && other_raw > 0
                    && self.vocab.word(other).chars().count() >= HYGIENE_MIN_CHARS
            })
            .collect();
        self.scratch.found = found;
        for other in neighbours {
            self.refresh_shadow(other);
        }
    }

    pub(crate) fn canonical(&mut self, id: u32) -> u32 {
        if !self.params.canonicalize
            || self.trusted(id)
            || self.vocab.word(id).chars().count() < HYGIENE_MIN_CHARS
        {
            return id;
        }
        let curr_raw = usize::try_from(id)
            .ok()
            .and_then(|idx| self.raw.get(idx))
            .copied()
            .unwrap_or(0);
        let next_raw = curr_raw.saturating_add(1);
        let allow_web = curr_raw < self.params.canon_max_count;
        let ratio = self.params.canon_ratio;

        let LearnScratch {
            chars, buf, word, ..
        } = &mut self.scratch;
        word.clear();
        word.push_str(self.vocab.word(id));
        let mut best = id;
        let mut best_score = 0.0;
        let (vocab, raws, web_id, flags, web) =
            (&self.vocab, &self.raw, &self.web_id, &self.flags, &self.web);

        for_each_neighbour(word, chars, buf, |candidate| {
            let Some(other) = vocab.find(candidate) else {
                return;
            };
            let Ok(other_idx) = usize::try_from(other) else {
                return;
            };
            let other_raw = raws.get(other_idx).copied().unwrap_or(0);
            let is_trusted = flags.get(other_idx).copied().unwrap_or(0) & TRUSTED != 0;
            let wid = web_id.get(other_idx).copied().unwrap_or(NONE);
            let web_count = if wid == NONE {
                0.0
            } else {
                usize::try_from(wid)
                    .ok()
                    .and_then(|idx| web.count.get(idx))
                    .copied()
                    .unwrap_or(0.0)
            };
            let score = if other_raw > 0 {
                if other_raw < ratio.saturating_mul(next_raw) || (!is_trusted && other_raw < 10) {
                    return;
                }
                f64::from(other_raw).mul_add(1e12, web_count)
            } else {
                if !allow_web || wid == NONE || !is_trusted {
                    return;
                }
                web_count
            };
            if score > best_score {
                best_score = score;
                best = other;
            }
        });
        best
    }
}
