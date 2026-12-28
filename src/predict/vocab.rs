//! Word-to-ID interning with lexicographic base ranks and sorted overflow.

use crate::predict::structures::hash_str;

const NO_ID: u32 = u32::MAX;

/// Interned vocabulary supporting O(log n) prefix range queries.
#[derive(Clone)]
pub struct Vocab {
    text: String,
    ends: Vec<u32>,
    base: usize,
    overflow: Vec<u32>,
    index: Vec<u32>,
    shift: u32,
}

impl Vocab {
    /// Build a vocabulary from a byte-sorted, deduplicated sequence of words.
    pub fn from_sorted<'word>(sorted: impl IntoIterator<Item = &'word str>) -> Self {
        let mut vocab = Self {
            text: String::new(),
            ends: Vec::new(),
            base: 0,
            overflow: Vec::new(),
            index: vec![NO_ID; 16],
            shift: 60,
        };
        for word in sorted {
            vocab.push(word);
        }
        vocab.base = vocab.ends.len();
        vocab
    }

    /// Build a vocabulary with pre-sized buffers for a known `(word_count, text_bytes)` footprint.
    pub(crate) fn from_sorted_exact<'word>(
        word_count: usize,
        text_bytes: usize,
        sorted: impl IntoIterator<Item = &'word str>,
    ) -> Self {
        let index_slots = word_count
            .saturating_mul(4)
            .div_ceil(3)
            .saturating_add(1)
            .next_power_of_two()
            .max(16);
        let mut vocab = Self {
            text: String::with_capacity(text_bytes),
            ends: Vec::with_capacity(word_count),
            base: 0,
            overflow: Vec::new(),
            index: vec![NO_ID; index_slots],
            shift: 64_u32.saturating_sub(index_slots.trailing_zeros()),
        };
        for word in sorted {
            vocab.push(word);
        }
        vocab.base = vocab.ends.len();
        vocab
    }

    fn push(&mut self, word: &str) -> u32 {
        let id = u32::try_from(self.ends.len()).unwrap_or(NO_ID.saturating_sub(1));
        self.text.push_str(word);
        let end_pos = u32::try_from(self.text.len()).unwrap_or(u32::MAX);
        self.ends.push(end_pos);
        if self.ends.len().saturating_add(1).saturating_mul(4) > self.index.len().saturating_mul(3)
        {
            self.rehash(self.index.len().saturating_mul(2).max(16));
        } else {
            let slot = self.slot(word);
            if let Some(entry) = self.index.get_mut(slot) {
                *entry = id;
            }
        }
        id
    }

    fn rehash(&mut self, slots: usize) {
        self.index = vec![NO_ID; slots];
        self.shift = 64_u32.saturating_sub(slots.trailing_zeros());
        for idx in 0..self.ends.len() {
            if let Ok(id) = u32::try_from(idx) {
                let slot = self.slot(self.word(id));
                if let Some(entry) = self.index.get_mut(slot) {
                    *entry = id;
                }
            }
        }
    }

    fn slot(&self, word: &str) -> usize {
        let mask = self.index.len().saturating_sub(1);
        let hashed = hash_str(word) >> self.shift;
        let mut pos = usize::try_from(hashed).unwrap_or(0) & mask;
        for _ in 0..self.index.len() {
            let id = self.index.get(pos).copied().unwrap_or(NO_ID);
            if id == NO_ID || self.word(id) == word {
                return pos;
            }
            pos = pos.saturating_add(1) & mask;
        }
        pos
    }

    /// Total number of interned words.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Returns `true` when the vocabulary has no words.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Number of sorted base words.
    pub const fn base_len(&self) -> usize {
        self.base
    }

    /// Number of overflow words awaiting compaction.
    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    /// Look up the string for `id`.
    pub fn word(&self, id: u32) -> &str {
        let Ok(idx) = usize::try_from(id) else {
            return "";
        };
        let start = if idx == 0 {
            0
        } else {
            self.ends
                .get(idx.saturating_sub(1))
                .and_then(|&end| usize::try_from(end).ok())
                .unwrap_or(0)
        };
        let end = self
            .ends
            .get(idx)
            .and_then(|&end_pos| usize::try_from(end_pos).ok())
            .unwrap_or(start);
        self.text.get(start..end).unwrap_or("")
    }

    /// Look up the ID of `word`, if interned.
    pub fn find(&self, word: &str) -> Option<u32> {
        let id = self.index.get(self.slot(word)).copied().unwrap_or(NO_ID);
        (id != NO_ID).then_some(id)
    }

    /// Intern `word`, returning `(id, inserted)`.
    pub fn intern(&mut self, word: &str) -> (u32, bool) {
        if let Some(id) = self.find(word) {
            return (id, false);
        }
        let id = self.push(word);
        let pos = self
            .overflow
            .partition_point(|&other| self.word(other) < word);
        self.overflow.insert(pos, id);
        (id, true)
    }

    /// Contiguous base ID range `[lo, hi)` of words starting with `prefix`.
    pub fn base_range(&self, prefix: &str) -> (usize, usize) {
        let (mut lo, mut hi) = (0usize, self.base);
        while lo < hi {
            let mid = lo.saturating_add(hi.saturating_sub(lo) / 2);
            let mid_id = u32::try_from(mid).unwrap_or(NO_ID);
            if self.word(mid_id) < prefix {
                lo = mid.saturating_add(1);
            } else {
                hi = mid;
            }
        }
        let (mut left, mut right) = (lo, self.base);
        while left < right {
            let mid = left.saturating_add(right.saturating_sub(left) / 2);
            let mid_id = u32::try_from(mid).unwrap_or(NO_ID);
            if self.word(mid_id).starts_with(prefix) {
                left = mid.saturating_add(1);
            } else {
                right = mid;
            }
        }
        (lo, left)
    }

    /// Slice of overflow IDs starting with `prefix`.
    pub fn overflow_range(&self, prefix: &str) -> &[u32] {
        let lo = self.overflow.partition_point(|&id| self.word(id) < prefix);
        let tail = self.overflow.get(lo..).unwrap_or(&[]);
        let len = tail.partition_point(|&id| self.word(id).starts_with(prefix));
        tail.get(..len).unwrap_or(&[])
    }

    /// Compact base and overflow into a single sorted base, returning `(new_vocab, old_to_new)`.
    pub fn compacted(&self) -> (Self, Vec<u32>) {
        let mut remap = vec![0u32; self.len()];
        let mut next = Self::from_sorted(std::iter::empty());
        next.text.reserve(self.text.len());
        next.ends.reserve(self.len());
        let (mut base_idx, mut over_idx) = (0usize, 0usize);
        while base_idx < self.base || over_idx < self.overflow.len() {
            let take_base = match (
                (base_idx < self.base).then_some(base_idx),
                self.overflow.get(over_idx).copied(),
            ) {
                (Some(b_idx), Some(over_id)) => {
                    let b_id = u32::try_from(b_idx).unwrap_or(NO_ID);
                    self.word(b_id) < self.word(over_id)
                }
                (Some(_), None) => true,
                (None, _) => false,
            };
            let old_id = if take_base {
                let picked = u32::try_from(base_idx).unwrap_or(0);
                base_idx = base_idx.saturating_add(1);
                picked
            } else {
                let picked = self.overflow.get(over_idx).copied().unwrap_or(0);
                over_idx = over_idx.saturating_add(1);
                picked
            };
            let new_id = u32::try_from(next.ends.len()).unwrap_or(0);
            if let Ok(old_usize) = usize::try_from(old_id) {
                if let Some(slot) = remap.get_mut(old_usize) {
                    *slot = new_id;
                }
            }
            next.text.push_str(self.word(old_id));
            next.ends
                .push(u32::try_from(next.text.len()).unwrap_or(u32::MAX));
        }
        next.base = next.ends.len();
        let target_slots = next
            .len()
            .saturating_mul(4)
            .div_ceil(3)
            .saturating_add(1)
            .next_power_of_two()
            .max(16);
        next.rehash(target_slots);
        (next, remap)
    }

    /// Heap bytes occupied by the vocabulary.
    pub const fn heap_bytes(&self) -> usize {
        self.text
            .capacity()
            .saturating_add(self.ends.capacity().saturating_mul(4))
            .saturating_add(self.overflow.capacity().saturating_mul(4))
            .saturating_add(self.index.capacity().saturating_mul(4))
    }

    /// Worst-case additional heap bytes required to intern one unseen word of `word_len` bytes.
    pub fn projected_intern_growth(&self, word_len: usize) -> usize {
        let mut growth = 0usize;
        if self.text.len().saturating_add(word_len) > self.text.capacity() {
            growth = growth.saturating_add(self.text.capacity().max(word_len).max(16));
        }
        if self.ends.len() == self.ends.capacity() {
            growth = growth.saturating_add(self.ends.capacity().max(4).saturating_mul(4));
        }
        if self.overflow.len() == self.overflow.capacity() {
            growth = growth.saturating_add(self.overflow.capacity().max(4).saturating_mul(4));
        }
        if self.ends.len().saturating_add(2).saturating_mul(4) > self.index.len().saturating_mul(3)
        {
            growth = growth.saturating_add(self.index.len().max(16).saturating_mul(4));
        }
        growth
    }
}
