//! Tuning parameters, session topic cache, and casing helpers for [`crate::predict::NgramPredictor`].

use std::collections::{HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::{
    error::DevToolsError,
    predict::{
        limits::{MAX_CACHE_WINDOW, MAX_SESSION_PROMPTS, NgramModelLimits},
        structures::FastMap,
        vocab::Vocab,
    },
};

/// Tuning parameters of the interpolated word trigram predictor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NgramParams {
    pub paste_weight: f64,
    pub mu1: f64,
    pub d2: f64,
    pub mu2: f64,
    pub d3: f64,
    pub mu3: f64,
    pub web_bigram: f64,
    pub top_k: usize,
    pub min_count: u32,
    pub canonicalize: bool,
    pub canon_max_count: u32,
    pub canon_ratio: u32,
    pub case_prior: f64,
    pub case_strength: f64,
    pub cache_weight: f64,
    pub cache_decay: f64,
    pub cache_context_boost: f64,
    pub cache_window: usize,
    pub session_weight: f64,
    pub session_prompts: usize,
    pub show_threshold: f64,
    #[serde(default)]
    pub limits: NgramModelLimits,
}

impl Default for NgramParams {
    fn default() -> Self {
        Self {
            paste_weight: 0.25,
            mu1: 10_000.0,
            d2: 0.9,
            mu2: 2.0,
            d3: 0.9,
            mu3: 2.0,
            web_bigram: 1.0,
            top_k: 6,
            min_count: 2,
            canonicalize: true,
            canon_max_count: 3,
            canon_ratio: 3,
            case_prior: 0.97,
            case_strength: 2.0,
            cache_weight: 0.5,
            cache_decay: 500.0,
            cache_context_boost: 4.0,
            cache_window: 4_000,
            session_weight: 0.02,
            session_prompts: 20,
            show_threshold: 0.15,
            limits: NgramModelLimits::default(),
        }
    }
}

impl NgramParams {
    /// Validate parameter and model resource bounds fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        let non_neg_finite = [
            ("paste_weight", self.paste_weight),
            ("mu1", self.mu1),
            ("d2", self.d2),
            ("mu2", self.mu2),
            ("d3", self.d3),
            ("mu3", self.mu3),
            ("web_bigram", self.web_bigram),
            ("case_strength", self.case_strength),
            ("cache_weight", self.cache_weight),
            ("cache_context_boost", self.cache_context_boost),
            ("session_weight", self.session_weight),
        ];
        for (field, value) in non_neg_finite {
            if !value.is_finite() || value < 0.0 {
                return Err(DevToolsError::InvalidConfig {
                    field,
                    reason: "must be finite and non-negative".to_owned(),
                });
            }
        }
        if !self.case_prior.is_finite() || !(0.0..=1.0).contains(&self.case_prior) {
            return Err(DevToolsError::InvalidConfig {
                field: "case_prior",
                reason: "must be finite and in 0.0..=1.0".to_owned(),
            });
        }
        if !self.cache_decay.is_finite() || self.cache_decay <= 0.0 {
            return Err(DevToolsError::InvalidConfig {
                field: "cache_decay",
                reason: "must be finite and > 0.0".to_owned(),
            });
        }
        if !self.show_threshold.is_finite() && self.show_threshold != f64::NEG_INFINITY {
            return Err(DevToolsError::InvalidConfig {
                field: "show_threshold",
                reason: "must be finite or -infinity".to_owned(),
            });
        }
        if self.top_k == 0 || self.top_k > 256 {
            return Err(DevToolsError::InvalidConfig {
                field: "top_k",
                reason: "must be in 1..=256".to_owned(),
            });
        }
        if self.cache_window > MAX_CACHE_WINDOW {
            return Err(DevToolsError::InvalidConfig {
                field: "cache_window",
                reason: format!("must be <= {MAX_CACHE_WINDOW}"),
            });
        }
        if self.session_prompts > MAX_SESSION_PROMPTS {
            return Err(DevToolsError::InvalidConfig {
                field: "session_prompts",
                reason: format!("must be <= {MAX_SESSION_PROMPTS}"),
            });
        }
        self.limits.validate()?;
        Ok(())
    }
}

/// Recent-prompt word counts acting as a session-level topic cache.
#[derive(Clone, Default)]
pub struct SessionCache {
    pub prompts: VecDeque<Vec<u32>>,
    counts: FastMap<u32, u32>,
    sorted: Vec<(u32, u32)>,
}

impl SessionCache {
    /// Push a prompt's word IDs into the bounded rolling session window.
    pub fn push(&mut self, words: Vec<u32>, capacity: usize, vocab: &Vocab) {
        self.push_bounded(words, capacity, usize::MAX, vocab);
    }

    /// Push at most `max_words_per_prompt` word IDs into the bounded rolling session window.
    pub fn push_bounded(
        &mut self,
        mut words: Vec<u32>,
        capacity: usize,
        max_words_per_prompt: usize,
        vocab: &Vocab,
    ) {
        if capacity == 0 {
            return;
        }
        words.truncate(max_words_per_prompt);
        words.shrink_to_fit();
        for &word_id in &words {
            let entry = self.counts.entry(word_id).or_default();
            *entry = entry.saturating_add(1);
        }
        self.prompts.push_back(words);
        while self.prompts.len() > capacity {
            if let Some(old_prompt) = self.prompts.pop_front() {
                for word_id in old_prompt {
                    if let Some(count) = self.counts.get_mut(&word_id) {
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            self.counts.remove(&word_id);
                        }
                    }
                }
            }
        }
        self.resort(vocab);
    }

    /// Construct a bounded [`SessionCache`] from validated prompts (oldest first) within
    /// `session_budget_bytes`, retaining the newest prompts that fit without sorting per prompt.
    pub(crate) fn from_restored_bounded(
        prompts: Vec<Vec<u32>>,
        capacity: usize,
        max_words_per_prompt: usize,
        session_budget_bytes: usize,
        vocab: &Vocab,
    ) -> Self {
        if capacity == 0 || max_words_per_prompt == 0 || session_budget_bytes == 0 {
            return Self::default();
        }
        let vocab_len = vocab.len();
        let skip = prompts.len().saturating_sub(capacity);
        let mut counts: FastMap<u32, u32> = FastMap::default();
        let mut prompt_seen: HashSet<u32> = HashSet::new();
        let mut kept_rev: Vec<Vec<u32>> = Vec::new();
        let mut kept_prompt_bytes = 0usize;

        for mut prompt in prompts.into_iter().skip(skip).rev() {
            prompt.retain(|&id| usize::try_from(id).is_ok_and(|idx| idx < vocab_len));
            prompt.truncate(max_words_per_prompt);
            if prompt.is_empty() {
                continue;
            }
            let prompt_bytes = prompt.len().saturating_mul(4).saturating_add(24);
            let next_prompt_bytes = kept_prompt_bytes.saturating_add(prompt_bytes);
            let next_deque_bytes = kept_rev.len().saturating_add(1).saturating_mul(24);
            if next_prompt_bytes.saturating_add(next_deque_bytes) > session_budget_bytes {
                break;
            }
            prompt_seen.clear();
            let mut unseen_ids = 0usize;
            for &id in &prompt {
                if !counts.contains_key(&id) && prompt_seen.insert(id) {
                    unseen_ids = unseen_ids.saturating_add(1);
                }
            }
            let next_unique = counts.len().saturating_add(unseen_ids);
            let next_counts_bytes = if next_unique == 0 {
                0
            } else {
                next_unique
                    .saturating_mul(8)
                    .div_ceil(7)
                    .next_power_of_two()
                    .max(4)
                    .saturating_mul(16)
            };
            let next_sorted_bytes = next_unique.saturating_mul(8);
            let projected = next_prompt_bytes
                .saturating_add(next_deque_bytes)
                .saturating_add(next_counts_bytes)
                .saturating_add(next_sorted_bytes);
            if projected > session_budget_bytes {
                break;
            }
            prompt.shrink_to_fit();
            for &word_id in &prompt {
                let entry = counts.entry(word_id).or_default();
                *entry = entry.saturating_add(1);
            }
            kept_prompt_bytes = next_prompt_bytes;
            kept_rev.push(prompt);
        }

        if kept_rev.is_empty() {
            return Self::default();
        }
        let mut ordered = VecDeque::with_capacity(kept_rev.len());
        for prompt in kept_rev.into_iter().rev() {
            ordered.push_back(prompt);
        }
        counts.shrink_to_fit();
        let mut sorted = Vec::with_capacity(counts.len());
        sorted.extend(counts.iter().map(|(&id, &count)| (id, count)));
        sorted.sort_unstable_by(|left, right| vocab.word(left.0).cmp(vocab.word(right.0)));
        Self {
            prompts: ordered,
            counts,
            sorted,
        }
    }

    /// Evict the oldest retained prompt from the session window, shrinking capacities so
    /// measured [`Self::heap_bytes`] reflects reclaimed memory.
    pub fn pop_oldest(&mut self, vocab: &Vocab) -> bool {
        let Some(old_prompt) = self.prompts.pop_front() else {
            return false;
        };
        for word_id in old_prompt {
            if let Some(count) = self.counts.get_mut(&word_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.counts.remove(&word_id);
                }
            }
        }
        if self.prompts.is_empty() {
            self.prompts = VecDeque::new();
            self.counts = FastMap::default();
            self.sorted = Vec::new();
        } else {
            self.prompts.shrink_to_fit();
            self.counts.shrink_to_fit();
            self.resort(vocab);
            self.sorted.shrink_to_fit();
        }
        true
    }

    /// Estimated heap bytes occupied by retained session prompts and lookup tables.
    pub fn heap_bytes(&self) -> usize {
        let prompt_vecs: usize = self
            .prompts
            .iter()
            .map(|prompt| prompt.capacity().saturating_mul(4).saturating_add(24))
            .sum();
        prompt_vecs
            .saturating_add(self.prompts.capacity().saturating_mul(24))
            .saturating_add(self.counts.capacity().saturating_mul(16))
            .saturating_add(self.sorted.capacity().saturating_mul(8))
    }

    fn resort(&mut self, vocab: &Vocab) {
        self.sorted.clear();
        self.sorted
            .extend(self.counts.iter().map(|(&id, &count)| (id, count)));
        self.sorted
            .sort_unstable_by(|left, right| vocab.word(left.0).cmp(vocab.word(right.0)));
    }

    /// Slice of `(word_id, count)` entries starting with `prefix`.
    pub fn range<'cache>(&'cache self, prefix: &str, vocab: &Vocab) -> &'cache [(u32, u32)] {
        let lo = self
            .sorted
            .partition_point(|&(id, _)| vocab.word(id) < prefix);
        let tail = self.sorted.get(lo..).unwrap_or(&[]);
        let len = tail.partition_point(|&(id, _)| vocab.word(id).starts_with(prefix));
        tail.get(..len).unwrap_or(&[])
    }

    /// Renumber every cached word ID after vocabulary compaction.
    pub fn remap(&mut self, remap: &[u32], vocab: &Vocab) {
        for prompt in &mut self.prompts {
            for word_id in prompt.iter_mut() {
                if let Some(&mapped) = usize::try_from(*word_id)
                    .ok()
                    .and_then(|idx| remap.get(idx))
                {
                    *word_id = mapped;
                }
            }
        }
        self.counts = self
            .counts
            .iter()
            .filter_map(|(&id, &count)| {
                let mapped = usize::try_from(id).ok().and_then(|idx| remap.get(idx))?;
                Some((*mapped, count))
            })
            .collect();
        self.resort(vocab);
    }
}

/// Lowercase remainder `rest` of a word after `typed` (`prefix_chars` characters),
/// uppercased when `typed` is ALLCAPS.
pub fn plain_suffix(rest: &str, typed: &str, prefix_chars: usize) -> String {
    if prefix_chars >= 2
        && typed.chars().any(char::is_alphabetic)
        && !typed.chars().any(char::is_lowercase)
    {
        rest.to_uppercase()
    } else {
        rest.to_owned()
    }
}
