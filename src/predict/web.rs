//! Instance-scoped web unigram/bigram prior and dictionary trust table (`CS-21`).
//!
//! Unlike process-global lazy caches, every [`WebPrior`] is constructed and owned per
//! instance (or shared explicitly via `Arc<WebPrior>`), ensuring zero process-global
//! mutable statics and enforcing pre-allocation word, bigram, dictionary, and heap
//! limits (`CS-37`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{
    error::DevToolsError,
    predict::{limits::budget_exceeded, text::lowercase_into},
};

/// Sentinel value indicating no bigram slot for a given web vocabulary word.
pub const NO_SLOT: u32 = u32::MAX;

/// Minimum web unigram count required to trust an out-of-dictionary word spelling.
pub const TRUSTED_WEB_COUNT: f64 = 200_000.0;

/// Maximum unigram entries accepted by [`WebPrior::from_entries`] (`CS-37`).
pub const MAX_WEB_PRIOR_WORDS: usize = 250_000;

/// Maximum UTF-8 byte length of any single unigram, bigram token, or dictionary word (`CS-37`).
pub const MAX_WEB_PRIOR_WORD_BYTES: usize = 256;

/// Maximum aggregate UTF-8 byte length across all web unigram words (`CS-37`).
pub const MAX_WEB_PRIOR_WORD_TEXT_BYTES: usize = 8 * 1024 * 1024;

/// Maximum bigram entries accepted by [`WebPrior::from_entries`] (`CS-37`).
pub const MAX_WEB_PRIOR_BIGRAMS: usize = 500_000;

/// Maximum aggregate UTF-8 bytes across all bigram contexts and followers (`CS-37`).
pub const MAX_WEB_PRIOR_BIGRAM_TEXT_BYTES: usize = 32 * 1024 * 1024;

/// Maximum dictionary-only entries accepted by [`WebPrior::from_entries`] (`CS-37`).
pub const MAX_WEB_PRIOR_DICT_WORDS: usize = 250_000;

/// Maximum aggregate UTF-8 byte length across all dictionary-only words (`CS-37`).
pub const MAX_WEB_PRIOR_DICT_BYTES: usize = 8 * 1024 * 1024;

/// Maximum total heap footprint permitted for a single [`WebPrior`] (32 MiB, `CS-37`).
pub const MAX_WEB_PRIOR_HEAP_BYTES: usize = 32 * 1024 * 1024;

/// Minimum configurable [`WebPriorLimits::max_heap_bytes`] (256 bytes).
pub const MIN_WEB_PRIOR_HEAP_BYTES: usize = 256;

/// Validated pre-allocation resource bounds for [`WebPrior`] (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPriorLimits {
    pub max_words: usize,
    pub max_word_bytes: usize,
    pub max_word_text_bytes: usize,
    pub max_bigrams: usize,
    pub max_bigram_text_bytes: usize,
    pub max_dict_words: usize,
    pub max_dict_bytes: usize,
    pub max_heap_bytes: usize,
}

impl Default for WebPriorLimits {
    fn default() -> Self {
        Self {
            max_words: MAX_WEB_PRIOR_WORDS,
            max_word_bytes: MAX_WEB_PRIOR_WORD_BYTES,
            max_word_text_bytes: MAX_WEB_PRIOR_WORD_TEXT_BYTES,
            max_bigrams: MAX_WEB_PRIOR_BIGRAMS,
            max_bigram_text_bytes: MAX_WEB_PRIOR_BIGRAM_TEXT_BYTES,
            max_dict_words: MAX_WEB_PRIOR_DICT_WORDS,
            max_dict_bytes: MAX_WEB_PRIOR_DICT_BYTES,
            max_heap_bytes: MAX_WEB_PRIOR_HEAP_BYTES,
        }
    }
}

impl WebPriorLimits {
    /// Validate every bound fail-closed against hard `CS-37` maxima.
    pub fn validate(&self) -> Result<(), DevToolsError> {
        check_range(
            "web_prior.max_words",
            self.max_words,
            1,
            MAX_WEB_PRIOR_WORDS,
        )?;
        check_range(
            "web_prior.max_word_bytes",
            self.max_word_bytes,
            4,
            MAX_WEB_PRIOR_WORD_BYTES,
        )?;
        check_range(
            "web_prior.max_word_text_bytes",
            self.max_word_text_bytes,
            4,
            MAX_WEB_PRIOR_WORD_TEXT_BYTES,
        )?;
        check_range(
            "web_prior.max_bigrams",
            self.max_bigrams,
            1,
            MAX_WEB_PRIOR_BIGRAMS,
        )?;
        check_range(
            "web_prior.max_bigram_text_bytes",
            self.max_bigram_text_bytes,
            4,
            MAX_WEB_PRIOR_BIGRAM_TEXT_BYTES,
        )?;
        check_range(
            "web_prior.max_dict_words",
            self.max_dict_words,
            1,
            MAX_WEB_PRIOR_DICT_WORDS,
        )?;
        check_range(
            "web_prior.max_dict_bytes",
            self.max_dict_bytes,
            4,
            MAX_WEB_PRIOR_DICT_BYTES,
        )?;
        check_range(
            "web_prior.max_heap_bytes",
            self.max_heap_bytes,
            MIN_WEB_PRIOR_HEAP_BYTES,
            MAX_WEB_PRIOR_HEAP_BYTES,
        )?;
        Ok(())
    }
}

fn check_range(
    field: &'static str,
    value: usize,
    min: usize,
    max: usize,
) -> Result<(), DevToolsError> {
    if value < min || value > max {
        return Err(DevToolsError::InvalidConfig {
            field,
            reason: format!("must be in {min}..={max}, got {value}"),
        });
    }
    Ok(())
}

const fn estimate_web_prior_heap_bytes(
    word_count: usize,
    word_text_bytes: usize,
    dict_count: usize,
    dict_text_bytes: usize,
    ctx_count: usize,
    bigram_count: usize,
) -> usize {
    let words_bytes = word_text_bytes.saturating_add(word_count.saturating_mul(4));
    let dict_bytes = dict_text_bytes.saturating_add(dict_count.saturating_mul(4));
    let per_word_arrays = word_count.saturating_mul(29).saturating_add(12);
    let csr_ctx_bytes = ctx_count.saturating_mul(12).saturating_add(4);
    let csr_bigram_bytes = bigram_count.saturating_mul(12);
    words_bytes
        .saturating_add(dict_bytes)
        .saturating_add(per_word_arrays)
        .saturating_add(csr_ctx_bytes)
        .saturating_add(csr_bigram_bytes)
}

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

    fn from_sorted_exact<'word>(
        word_count: usize,
        text_bytes: usize,
        words: impl IntoIterator<Item = &'word str>,
    ) -> Self {
        let mut text = String::with_capacity(text_bytes);
        let mut ends = Vec::with_capacity(word_count);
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
    max_word_bytes: usize,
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
            max_word_bytes: 0,
        }
    }

    /// Build a validated, instance-scoped [`WebPrior`] from unigrams, bigrams, and
    /// dictionary-only trusted spellings enforcing default [`WebPriorLimits`] before allocation.
    pub fn from_entries(
        unigrams: &[WebUnigramEntry],
        bigrams: &[WebBigramEntry],
        extra_dict_words: &[String],
    ) -> Result<Self, DevToolsError> {
        Self::from_entries_with_limits(
            unigrams,
            bigrams,
            extra_dict_words,
            WebPriorLimits::default(),
        )
    }

    /// Build a validated, instance-scoped [`WebPrior`] enforcing explicit [`WebPriorLimits`]
    /// fail-closed before allocation (`CS-37`).
    pub fn from_entries_with_limits(
        unigrams: &[WebUnigramEntry],
        bigrams: &[WebBigramEntry],
        extra_dict_words: &[String],
        limits: WebPriorLimits,
    ) -> Result<Self, DevToolsError> {
        limits.validate()?;

        if unigrams.len() > limits.max_words {
            return Err(budget_exceeded(
                "web_prior_words",
                unigrams.len(),
                limits.max_words,
            ));
        }
        if bigrams.len() > limits.max_bigrams {
            return Err(budget_exceeded(
                "web_prior_bigrams",
                bigrams.len(),
                limits.max_bigrams,
            ));
        }
        if extra_dict_words.len() > limits.max_dict_words {
            return Err(budget_exceeded(
                "web_prior_dict_words",
                extra_dict_words.len(),
                limits.max_dict_words,
            ));
        }

        // Pre-allocation structural and per-word byte validation across all inputs.
        for entry in unigrams {
            if entry.word.is_empty() || !entry.count.is_finite() || entry.count < 0.0 {
                return Err(DevToolsError::InvalidConfig {
                    field: "web_unigram",
                    reason: "word must be non-empty with finite non-negative count".to_owned(),
                });
            }
            if entry.word.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    entry.word.len(),
                    limits.max_word_bytes,
                ));
            }
        }
        let mut bigram_text_bytes = 0usize;
        for bigram in bigrams {
            if !bigram.probability.is_finite() || !(0.0..=1.0).contains(&bigram.probability) {
                return Err(DevToolsError::InvalidConfig {
                    field: "web_bigram.probability",
                    reason: "probability must be finite and in 0.0..=1.0".to_owned(),
                });
            }
            if bigram.context.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    bigram.context.len(),
                    limits.max_word_bytes,
                ));
            }
            if bigram.follower.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    bigram.follower.len(),
                    limits.max_word_bytes,
                ));
            }
            bigram_text_bytes = bigram_text_bytes
                .saturating_add(bigram.context.len())
                .saturating_add(bigram.follower.len());
            if bigram_text_bytes > limits.max_bigram_text_bytes {
                return Err(budget_exceeded(
                    "web_prior_bigram_text_bytes",
                    bigram_text_bytes,
                    limits.max_bigram_text_bytes,
                ));
            }
        }
        for word in extra_dict_words {
            if word.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    word.len(),
                    limits.max_word_bytes,
                ));
            }
        }

        let mut lower_buf = String::with_capacity(limits.max_word_bytes.min(128));
        let mut merged_uni: BTreeMap<String, (f64, bool)> = BTreeMap::new();
        let mut word_text_bytes = 0usize;
        let mut max_word_bytes = 0usize;

        for entry in unigrams {
            lowercase_into(&entry.word, &mut lower_buf);
            if lower_buf.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    lower_buf.len(),
                    limits.max_word_bytes,
                ));
            }
            if let Some(slot) = merged_uni.get_mut(lower_buf.as_str()) {
                let next_count = slot.0 + entry.count;
                if !next_count.is_finite() {
                    return Err(DevToolsError::InvalidConfig {
                        field: "web_unigram.count",
                        reason: "merged unigram count overflowed to non-finite float".to_owned(),
                    });
                }
                slot.0 = next_count;
                slot.1 = slot.1 || entry.in_dict;
            } else {
                let next_words = merged_uni.len().saturating_add(1);
                let next_text_bytes = word_text_bytes.saturating_add(lower_buf.len());
                if next_text_bytes > limits.max_word_text_bytes {
                    return Err(budget_exceeded(
                        "web_prior_word_text_bytes",
                        next_text_bytes,
                        limits.max_word_text_bytes,
                    ));
                }
                let projected_heap =
                    estimate_web_prior_heap_bytes(next_words, next_text_bytes, 0, 0, 0, 0);
                if projected_heap > limits.max_heap_bytes {
                    return Err(budget_exceeded(
                        "web_prior_heap_bytes",
                        projected_heap,
                        limits.max_heap_bytes,
                    ));
                }
                max_word_bytes = max_word_bytes.max(lower_buf.len());
                word_text_bytes = next_text_bytes;
                merged_uni.insert(lower_buf.clone(), (entry.count, entry.in_dict));
            }
        }

        let word_count = merged_uni.len();
        let words = SortedWords::from_sorted_exact(
            word_count,
            word_text_bytes,
            merged_uni.keys().map(String::as_str),
        );
        let mut count = Vec::with_capacity(word_count);
        let mut in_dict = Vec::with_capacity(word_count);
        let mut total = 0.0;
        for &(cnt, dict) in merged_uni.values() {
            let next_total = total + cnt;
            if !next_total.is_finite() {
                return Err(DevToolsError::InvalidConfig {
                    field: "web_unigram.count",
                    reason: "aggregate unigram count overflowed to non-finite float".to_owned(),
                });
            }
            count.push(cnt);
            in_dict.push(dict);
            total = next_total;
        }
        drop(merged_uni);

        let mut p0 = Vec::with_capacity(word_count);
        if total > 0.0 {
            for &cnt in &count {
                p0.push(cnt / total);
            }
        } else {
            p0.resize(word_count, 0.0);
        }
        let mut p0_cum = Vec::with_capacity(word_count.saturating_add(1));
        let mut acc = 0.0;
        p0_cum.push(0.0);
        for &prob in &p0 {
            acc += prob;
            p0_cum.push(acc);
        }

        let mut dict_set: BTreeSet<String> = BTreeSet::new();
        let mut dict_text_bytes = 0usize;
        for word in extra_dict_words {
            if word.is_empty() {
                continue;
            }
            lowercase_into(word, &mut lower_buf);
            if lower_buf.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    lower_buf.len(),
                    limits.max_word_bytes,
                ));
            }
            if words.find(&lower_buf).is_some() || dict_set.contains(lower_buf.as_str()) {
                continue;
            }
            let next_dict_words = dict_set.len().saturating_add(1);
            let next_dict_bytes = dict_text_bytes.saturating_add(lower_buf.len());
            if next_dict_bytes > limits.max_dict_bytes {
                return Err(budget_exceeded(
                    "web_prior_dict_bytes",
                    next_dict_bytes,
                    limits.max_dict_bytes,
                ));
            }
            let projected_heap = estimate_web_prior_heap_bytes(
                word_count,
                word_text_bytes,
                next_dict_words,
                next_dict_bytes,
                0,
                0,
            );
            if projected_heap > limits.max_heap_bytes {
                return Err(budget_exceeded(
                    "web_prior_heap_bytes",
                    projected_heap,
                    limits.max_heap_bytes,
                ));
            }
            dict_text_bytes = next_dict_bytes;
            dict_set.insert(lower_buf.clone());
        }
        let dict_count = dict_set.len();
        let dict_only = SortedWords::from_sorted_exact(
            dict_count,
            dict_text_bytes,
            dict_set.iter().map(String::as_str),
        );
        drop(dict_set);

        let mut ctx_buf = lower_buf;
        let mut fol_buf = String::with_capacity(limits.max_word_bytes.min(128));
        let mut grouped: BTreeMap<usize, BTreeMap<u32, f64>> = BTreeMap::new();
        let mut distinct_bigrams = 0usize;

        for bigram in bigrams {
            lowercase_into(&bigram.context, &mut ctx_buf);
            if ctx_buf.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    ctx_buf.len(),
                    limits.max_word_bytes,
                ));
            }
            let ctx_idx = if ctx_buf == "<s>" {
                word_count
            } else if let Some(idx) = words.find(&ctx_buf) {
                idx
            } else {
                continue;
            };
            lowercase_into(&bigram.follower, &mut fol_buf);
            if fol_buf.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "web_prior_word_bytes",
                    fol_buf.len(),
                    limits.max_word_bytes,
                ));
            }
            let Some(fol_idx) = words.find(&fol_buf) else {
                continue;
            };
            let Ok(fol_u32) = u32::try_from(fol_idx) else {
                continue;
            };
            let already_present = grouped
                .get(&ctx_idx)
                .is_some_and(|followers| followers.contains_key(&fol_u32));
            if !already_present {
                let next_contexts = grouped
                    .len()
                    .saturating_add(usize::from(!grouped.contains_key(&ctx_idx)));
                let next_bigrams = distinct_bigrams.saturating_add(1);
                let projected_heap = estimate_web_prior_heap_bytes(
                    word_count,
                    word_text_bytes,
                    dict_count,
                    dict_text_bytes,
                    next_contexts,
                    next_bigrams,
                );
                if projected_heap > limits.max_heap_bytes {
                    return Err(budget_exceeded(
                        "web_prior_heap_bytes",
                        projected_heap,
                        limits.max_heap_bytes,
                    ));
                }
                distinct_bigrams = next_bigrams;
            }
            grouped
                .entry(ctx_idx)
                .or_default()
                .insert(fol_u32, bigram.probability);
        }

        let mut slot = vec![NO_SLOT; word_count.saturating_add(1)];
        let mut start = Vec::with_capacity(grouped.len().saturating_add(1));
        let mut follower = Vec::with_capacity(distinct_bigrams);
        let mut prob = Vec::with_capacity(distinct_bigrams);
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

        let prior = Self {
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
            max_word_bytes,
        };
        let actual_heap = prior.heap_bytes();
        if actual_heap > limits.max_heap_bytes {
            return Err(budget_exceeded(
                "web_prior_heap_bytes",
                actual_heap,
                limits.max_heap_bytes,
            ));
        }
        Ok(prior)
    }

    /// Number of words in the web vocabulary.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Returns `true` when the web prior contains no words.
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Total number of stored bigram CSR entries.
    pub fn bigram_count(&self) -> usize {
        self.follower.len()
    }

    /// Number of dictionary-only trusted spellings stored outside the web unigram table.
    pub fn dict_only_len(&self) -> usize {
        self.dict_only.len()
    }

    /// Maximum UTF-8 byte length among all words stored in the web unigram vocabulary.
    pub const fn max_word_bytes(&self) -> usize {
        self.max_word_bytes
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
