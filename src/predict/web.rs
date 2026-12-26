//! Instance-scoped web unigram/bigram prior and dictionary trust table (`CS-21`).
//!
//! Unlike process-global lazy caches, every [`WebPrior`] is constructed and owned per
//! instance (or shared explicitly via `Arc<WebPrior>`), ensuring zero process-global
//! mutable statics.

use std::collections::BTreeMap;

use crate::error::DevToolsError;

/// Sentinel value indicating no bigram slot for a given web vocabulary word.
pub const NO_SLOT: u32 = u32::MAX;

/// Minimum web unigram count required to trust an out-of-dictionary word spelling.
pub const TRUSTED_WEB_COUNT: f64 = 200_000.0;

/// Maximum unigram entries accepted by [`WebPrior::from_entries`] (`CS-37`).
pub const MAX_WEB_PRIOR_WORDS: usize = 250_000;

/// One unigram entry passed into [`WebPrior::from_entries`].
#[derive(Debug, Clone, PartialEq)]
pub struct WebUnigramEntry {
    pub word: String,
    pub count: f64,
    pub in_dict: bool,
}

/// One bigram entry `(context -> follower)` passed into [`WebPrior::from_entries`].
///
/// Use `"<s>"` as `context` for sentence-start bigrams.
#[derive(Debug, Clone, PartialEq)]
pub struct WebBigramEntry {
    pub context: String,
    pub follower: String,
    pub probability: f64,
}

/// Sorted compact string table storing words in UTF-8 byte order.
#[derive(Debug, Clone, Default)]
pub struct SortedWords {
    text: String,
    ends: Vec<u32>,
}

impl SortedWords {
    /// Build a sorted word table from an iterator of strictly increasing words.
    pub fn from_sorted<'word>(words: impl IntoIterator<Item = &'word str>) -> Self {
        let mut text = String::new();
        let mut ends = Vec::new();
        for word in words {
            text.push_str(word);
            ends.push(u32::try_from(text.len()).unwrap_or(u32::MAX));
        }
        Self { text, ends }
    }

    /// Number of stored words.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Returns `true` when empty.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Retrieve word at index `idx`.
    pub fn get(&self, idx: usize) -> &str {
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

    /// First index whose word is `>= key`.
    pub fn lower_bound(&self, key: &str) -> usize {
        let (mut lo, mut hi) = (0usize, self.len());
        while lo < hi {
            let mid = lo.saturating_add(hi.saturating_sub(lo) / 2);
            if self.get(mid) < key {
                lo = mid.saturating_add(1);
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Contiguous index range `[lo, hi)` of words starting with `prefix`.
    pub fn range(&self, prefix: &str) -> (usize, usize) {
        let lo = self.lower_bound(prefix);
        let (mut left, mut right) = (lo, self.len());
        while left < right {
            let mid = left.saturating_add(right.saturating_sub(left) / 2);
            if self.get(mid).starts_with(prefix) {
                left = mid.saturating_add(1);
            } else {
                right = mid;
            }
        }
        (lo, left)
    }

    /// Exact index of `word`, if present.
    pub fn find(&self, word: &str) -> Option<usize> {
        let pos = self.lower_bound(word);
        (pos < self.len() && self.get(pos) == word).then_some(pos)
    }

    /// Heap bytes occupied by this table.
    pub const fn heap_bytes(&self) -> usize {
        self.text
            .capacity()
            .saturating_add(self.ends.capacity().saturating_mul(4))
    }
}

/// Instance-scoped web unigram/bigram prior and dictionary table.
#[derive(Debug, Clone)]
pub struct WebPrior {
    pub words: SortedWords,
    pub count: Vec<f64>,
    pub p0: Vec<f64>,
    pub p0_cum: Vec<f64>,
    in_dict: Vec<bool>,
    dict_only: SortedWords,
    slot: Vec<u32>,
    start: Vec<u32>,
    pub follower: Vec<u32>,
    pub prob: Vec<f64>,
    pub covered: Vec<f64>,
}

impl Default for WebPrior {
    fn default() -> Self {
        Self::empty()
    }
}

impl WebPrior {
    /// Construct an empty prior (personal n-gram learning with zero static background prior).
    pub fn empty() -> Self {
        Self {
            words: SortedWords::default(),
            count: Vec::new(),
            p0: Vec::new(),
            p0_cum: vec![0.0],
            in_dict: Vec::new(),
            dict_only: SortedWords::default(),
            slot: vec![NO_SLOT],
            start: vec![0],
            follower: Vec::new(),
            prob: Vec::new(),
            covered: Vec::new(),
        }
    }

    /// Build a validated, instance-scoped [`WebPrior`] from unigrams, bigrams, and
    /// dictionary-only trusted spellings.
    pub fn from_entries(
        unigrams: &[WebUnigramEntry],
        bigrams: &[WebBigramEntry],
        extra_dict_words: &[String],
    ) -> Result<Self, DevToolsError> {
        if unigrams.len() > MAX_WEB_PRIOR_WORDS {
            return Err(DevToolsError::BudgetExceeded {
                resource: "web_prior_words",
                observed: u64::try_from(unigrams.len()).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_WEB_PRIOR_WORDS).unwrap_or(u64::MAX),
            });
        }

        let mut merged_uni: BTreeMap<String, (f64, bool)> = BTreeMap::new();
        for entry in unigrams {
            if entry.word.is_empty() || !entry.count.is_finite() || entry.count < 0.0 {
                return Err(DevToolsError::InvalidConfig {
                    field: "web_unigram",
                    reason: "word must be non-empty with finite non-negative count".to_owned(),
                });
            }
            let lower = entry.word.to_lowercase();
            let slot = merged_uni.entry(lower).or_insert((0.0, false));
            slot.0 += entry.count;
            slot.1 = slot.1 || entry.in_dict;
        }

        let words = SortedWords::from_sorted(merged_uni.keys().map(String::as_str));
        let word_count = words.len();
        let count: Vec<f64> = merged_uni.values().map(|&(cnt, _)| cnt).collect();
        let in_dict: Vec<bool> = merged_uni.values().map(|&(_, dict)| dict).collect();

        let total: f64 = count.iter().copied().sum();
        let p0: Vec<f64> = if total > 0.0 {
            count.iter().map(|&cnt| cnt / total).collect()
        } else {
            vec![0.0; word_count]
        };
        let mut p0_cum = Vec::with_capacity(word_count.saturating_add(1));
        let mut acc = 0.0;
        p0_cum.push(0.0);
        for &prob in &p0 {
            acc += prob;
            p0_cum.push(acc);
        }

        let mut dict_extra: Vec<String> = extra_dict_words
            .iter()
            .map(|word| word.to_lowercase())
            .filter(|word| !word.is_empty() && words.find(word).is_none())
            .collect();
        dict_extra.sort_unstable();
        dict_extra.dedup();
        let dict_only = SortedWords::from_sorted(dict_extra.iter().map(String::as_str));

        let mut grouped: BTreeMap<usize, BTreeMap<u32, f64>> = BTreeMap::new();
        for bigram in bigrams {
            if !bigram.probability.is_finite() || !(0.0..=1.0).contains(&bigram.probability) {
                return Err(DevToolsError::InvalidConfig {
                    field: "web_bigram.probability",
                    reason: "probability must be finite and in 0.0..=1.0".to_owned(),
                });
            }
            let ctx_lower = bigram.context.to_lowercase();
            let ctx_idx = if ctx_lower == "<s>" {
                word_count
            } else if let Some(idx) = words.find(&ctx_lower) {
                idx
            } else {
                continue;
            };
            let fol_lower = bigram.follower.to_lowercase();
            let Some(fol_idx) = words.find(&fol_lower) else {
                continue;
            };
            let Ok(fol_u32) = u32::try_from(fol_idx) else {
                continue;
            };
            grouped
                .entry(ctx_idx)
                .or_default()
                .insert(fol_u32, bigram.probability);
        }

        let mut slot = vec![NO_SLOT; word_count.saturating_add(1)];
        let mut start = Vec::with_capacity(grouped.len().saturating_add(1));
        let mut follower = Vec::new();
        let mut prob = Vec::new();
        let mut covered = Vec::with_capacity(grouped.len());

        for (slot_idx, (ctx_idx, followers)) in grouped.into_iter().enumerate() {
            if let (Some(target), Ok(slot_u32)) = (slot.get_mut(ctx_idx), u32::try_from(slot_idx)) {
                *target = slot_u32;
            }
            start.push(u32::try_from(follower.len()).unwrap_or(u32::MAX));
            let mut mass = 0.0;
            for (fol_id, probability) in followers {
                follower.push(fol_id);
                prob.push(probability);
                mass += probability;
            }
            covered.push(mass.min(1.0));
        }
        start.push(u32::try_from(follower.len()).unwrap_or(u32::MAX));

        Ok(Self {
            words,
            count,
            p0,
            p0_cum,
            in_dict,
            dict_only,
            slot,
            start,
            follower,
            prob,
            covered,
        })
    }

    /// Number of words in the web vocabulary.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Returns `true` when the web prior contains no words.
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Whether web vocabulary word `idx` belongs to the trusted dictionary.
    pub fn in_dict(&self, idx: usize) -> bool {
        self.in_dict.get(idx).copied().unwrap_or(false)
    }

    /// Whether `word` (lowercase) is a trusted real spelling.
    pub fn trusted(&self, word: &str, web_id: Option<usize>) -> bool {
        match web_id {
            Some(idx) => {
                self.in_dict(idx)
                    || self.count.get(idx).copied().unwrap_or(0.0) >= TRUSTED_WEB_COUNT
            }
            None => self.dict_only.find(word).is_some(),
        }
    }

    /// Bigram CSR slot of context web ID (`self.len()` corresponds to sentence start `<s>`).
    pub fn slot(&self, idx: usize) -> u32 {
        self.slot.get(idx).copied().unwrap_or(NO_SLOT)
    }

    /// Row range `[lo, hi)` of bigram CSR slot `slot_id`.
    pub fn rows(&self, slot_id: u32) -> (usize, usize) {
        let Ok(idx) = usize::try_from(slot_id) else {
            return (0, 0);
        };
        let lo = self
            .start
            .get(idx)
            .and_then(|&val| usize::try_from(val).ok())
            .unwrap_or(0);
        let hi = self
            .start
            .get(idx.saturating_add(1))
            .and_then(|&val| usize::try_from(val).ok())
            .unwrap_or(lo);
        (lo, hi)
    }

    /// First CSR row in `slot_id` with follower ID `>= target_id`.
    pub fn lower_row(&self, slot_id: u32, target_id: u32) -> usize {
        let (lo, hi) = self.rows(slot_id);
        let slice = self.follower.get(lo..hi).unwrap_or(&[]);
        lo.saturating_add(slice.partition_point(|&entry| entry < target_id))
    }

    /// `P_web(target_id | slot_id)`, or `0.0` when absent.
    pub fn prob_of(&self, slot_id: u32, target_id: u32) -> f64 {
        let (_, hi) = self.rows(slot_id);
        let pos = self.lower_row(slot_id, target_id);
        if pos < hi && self.follower.get(pos).copied() == Some(target_id) {
            self.prob.get(pos).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    }

    /// Heap bytes occupied by this prior.
    pub const fn heap_bytes(&self) -> usize {
        self.words
            .heap_bytes()
            .saturating_add(self.dict_only.heap_bytes())
            .saturating_add(self.count.capacity().saturating_mul(8))
            .saturating_add(self.p0.capacity().saturating_mul(8))
            .saturating_add(self.p0_cum.capacity().saturating_mul(8))
            .saturating_add(self.in_dict.capacity())
            .saturating_add(self.slot.capacity().saturating_mul(4))
            .saturating_add(self.start.capacity().saturating_mul(4))
            .saturating_add(self.follower.capacity().saturating_mul(4))
            .saturating_add(self.prob.capacity().saturating_mul(8))
            .saturating_add(self.covered.capacity().saturating_mul(8))
    }
}
