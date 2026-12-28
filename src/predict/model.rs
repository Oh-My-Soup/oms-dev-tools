//! Personal interpolated absolute-discounting word trigram model state.
//!
//! Pure Rust, 100% instance-scoped (`CS-21`), zero Apple `AppKit` FFI (`CS-22`), with
//! vocabulary hygiene (Damerau-1 canonicalization and habitual slip shadowing) and strict
//! pre-allocation resource limits (`CS-37`).

use std::sync::Arc;

use crate::{
    error::DevToolsError,
    predict::{
        limits::{budget_exceeded, estimate_initial_model_heap_bytes, vec_push_growth_bytes},
        params::{NgramParams, SessionCache, plain_suffix},
        prose::{self, ProseWord},
        structures::{FastMap, Fenwick, Followers, IdTable, MaxTree},
        text::{BOS, ContextSlot, case_tail_into, context_before, lowercase_into},
        vocab::Vocab,
        web::{NO_SLOT, WebPrior},
    },
};

/// Sentinel ID meaning absent / unresolved.
pub const NONE: u32 = u32::MAX;

/// Flag: trusted real spelling (dictionary or frequent web word).
pub(crate) const TRUSTED: u8 = 1;

/// Flag: habitual slip of a real word the user types; suppressed from suggestions.
pub(crate) const SHADOWED: u8 = 2;

/// Flag: another misspelling in the vocabulary is one slip away from this word.
pub(crate) const WATCH: u8 = 4;

/// Words shorter than this (in Unicode scalars) are never folded or shadowed.
pub(crate) const HYGIENE_MIN_CHARS: usize = 5;

/// Overflow size triggering vocabulary compaction into the sorted base.
const COMPACT_AT: usize = 4_096;

#[derive(Default)]
pub(crate) struct LearnScratch {
    pub(crate) chars: Vec<char>,
    pub(crate) buf: String,
    pub(crate) found: Vec<u32>,
    prev_prev: String,
    prev: String,
    pub(crate) word: String,
    tail: String,
    folds: Vec<(u32, u32)>,
}

/// Internal learned state of [`crate::predict::NgramPredictor`].
pub struct NgramModel {
    pub params: NgramParams,
    pub web: Arc<WebPrior>,
    pub vocab: Vocab,
    pub count: Vec<f64>,
    pub raw: Vec<u32>,
    pub web_id: Vec<u32>,
    pub(crate) flags: Vec<u8>,
    pub ctx_slot: Vec<u32>,
    pub followers: Vec<Followers>,
    pub total: f64,
    pub web_to_id: Vec<u32>,
    pub(crate) fenwick: Fenwick,
    pub(crate) max_tree: MaxTree,
    pub pairs: IdTable<u32>,
    pub pair_total: Vec<f64>,
    pub pair_types: Vec<u32>,
    pub tri: IdTable<f64>,
    pub tails: FastMap<u32, Vec<(Box<str>, f64)>>,
    pub session: SessionCache,
    pub bos: u32,
    pub version: u64,
    pub(crate) base_prior_words: usize,
    pub(crate) bigram_count: usize,
    pub(crate) scratch: LearnScratch,
}

impl NgramModel {
    /// Construct a validated fresh model seeded with `web` and the sentence-start pseudo-word,
    /// failing closed before allocation if `params` or resource limits are invalid (`CS-37`).
    pub fn new(params: NgramParams, web: Arc<WebPrior>) -> Result<Self, DevToolsError> {
        Self::try_new(params, web)
    }

    /// Construct a validated fresh model fail-closed before allocation (`CS-37`).
    pub fn try_new(params: NgramParams, web: Arc<WebPrior>) -> Result<Self, DevToolsError> {
        Self::try_with_words(params, web, Vec::new())
    }

    /// Construct a validated model whose sorted base holds `web`, `BOS`, and `extra`,
    /// failing closed before allocation if `params`, word length, vocabulary, or heap caps
    /// are exceeded (`CS-37`).
    pub fn with_words(
        params: NgramParams,
        web: Arc<WebPrior>,
        extra: Vec<&str>,
    ) -> Result<Self, DevToolsError> {
        Self::try_with_words(params, web, extra)
    }

    /// Construct a validated model whose sorted base holds `web`, `BOS`, and `extra`,
    /// failing closed before allocation if word length, vocabulary, or heap caps are exceeded.
    pub fn try_with_words(
        params: NgramParams,
        web: Arc<WebPrior>,
        mut extra: Vec<&str>,
    ) -> Result<Self, DevToolsError> {
        params.validate()?;
        let limits = params.limits;
        for &word in &extra {
            if word.is_empty() {
                return Err(DevToolsError::InvalidConfig {
                    field: "extra_words",
                    reason: "vocabulary word must not be empty".to_owned(),
                });
            }
            if word != BOS && word.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "ngram_word_bytes",
                    word.len(),
                    limits.max_word_bytes,
                ));
            }
        }
        extra.retain(|&word| word != BOS && web.words.find(word).is_none());
        extra.sort_unstable();
        extra.dedup();
        if extra.len() > limits.max_vocab_words {
            return Err(budget_exceeded(
                "ngram_vocab_words",
                extra.len(),
                limits.max_vocab_words,
            ));
        }

        let has_bos_in_web = web.words.find(BOS).is_some();
        let base_prior_words = web.len().saturating_add(usize::from(!has_bos_in_web));
        let total_vocab_len = base_prior_words.saturating_add(extra.len());
        let extra_text_bytes: usize = extra
            .iter()
            .fold(0usize, |acc, word| acc.saturating_add(word.len()));
        let web_text_bytes = (0..web.len()).fold(0usize, |acc, idx| {
            acc.saturating_add(web.words.get(idx).len())
        });
        let total_text_bytes = web_text_bytes
            .saturating_add(if has_bos_in_web { 0 } else { BOS.len() })
            .saturating_add(extra_text_bytes);
        let estimated_heap =
            estimate_initial_model_heap_bytes(total_vocab_len, total_text_bytes, web.len());
        if estimated_heap > limits.max_heap_bytes {
            return Err(budget_exceeded(
                "ngram_heap_bytes",
                estimated_heap,
                limits.max_heap_bytes,
            ));
        }

        if !has_bos_in_web {
            extra.push(BOS);
            extra.sort_unstable();
        }
        let model = Self::build_validated(
            params,
            web,
            extra,
            base_prior_words,
            total_vocab_len,
            total_text_bytes,
        );
        if model.heap_bytes() > limits.max_heap_bytes {
            return Err(budget_exceeded(
                "ngram_heap_bytes",
                model.heap_bytes(),
                limits.max_heap_bytes,
            ));
        }
        Ok(model)
    }

    fn build_validated(
        params: NgramParams,
        web: Arc<WebPrior>,
        extra: Vec<&str>,
        base_prior_words: usize,
        total_vocab_len: usize,
        total_text_bytes: usize,
    ) -> Self {
        let mut web_words = (0..web.len()).map(|idx| web.words.get(idx)).peekable();
        let mut extra_words = extra.into_iter().peekable();
        let merged = std::iter::from_fn(|| match (web_words.peek(), extra_words.peek()) {
            (Some(web_word), Some(ext_word)) if ext_word < web_word => extra_words.next(),
            (Some(_), _) => web_words.next(),
            (None, _) => extra_words.next(),
        });
        let vocab = Vocab::from_sorted_exact(total_vocab_len, total_text_bytes, merged);
        let vocab_len = vocab.len();
        let mut web_id = vec![NONE; vocab_len];
        let mut web_to_id = vec![NONE; web.len()];
        let mut flags = vec![0u8; vocab_len];

        for (web_idx, slot) in web_to_id.iter_mut().enumerate() {
            if let Some(id) = vocab.find(web.words.get(web_idx)) {
                *slot = id;
                if let (Ok(id_usize), Ok(web_u32)) = (usize::try_from(id), u32::try_from(web_idx)) {
                    if let Some(entry) = web_id.get_mut(id_usize) {
                        *entry = web_u32;
                    }
                }
            }
        }
        for idx in 0..vocab_len {
            if let Ok(id) = u32::try_from(idx) {
                let wid = web_id.get(idx).copied().unwrap_or(NONE);
                let web_ref = (wid != NONE).then(|| usize::try_from(wid).ok()).flatten();
                if web.trusted(vocab.word(id), web_ref) {
                    if let Some(flag) = flags.get_mut(idx) {
                        *flag = TRUSTED;
                    }
                }
            }
        }
        let bos = vocab.find(BOS).unwrap_or(NONE);
        let mut model = Self {
            params,
            web,
            vocab,
            count: vec![0.0; vocab_len],
            raw: vec![0; vocab_len],
            web_id,
            flags,
            ctx_slot: vec![NONE; vocab_len],
            followers: Vec::new(),
            total: 0.0,
            web_to_id,
            fenwick: Fenwick::default(),
            max_tree: MaxTree::default(),
            pairs: IdTable::with_capacity(16),
            pair_total: Vec::new(),
            pair_types: Vec::new(),
            tri: IdTable::with_capacity(16),
            tails: FastMap::default(),
            session: SessionCache::default(),
            bos,
            version: 0,
            base_prior_words,
            bigram_count: 0,
            scratch: LearnScratch::default(),
        };
        model.rebuild_ranges();
        model
    }

    /// Number of learned vocabulary words beyond the shared web prior and `BOS`.
    pub fn learned_vocab_len(&self) -> usize {
        self.vocab.len().saturating_sub(self.base_prior_words)
    }

    /// Total number of stored bigram follower entries across all contexts.
    pub const fn bigram_count(&self) -> usize {
        self.bigram_count
    }

    /// Number of distinct trigram context pairs `(u, v)`.
    pub fn trigram_pair_count(&self) -> usize {
        self.pair_total.len()
    }

    /// Number of distinct trigram entries `(u, v, w)`.
    pub const fn trigram_count(&self) -> usize {
        self.tri.len()
    }

    /// Number of distinct words tracked in the case-tail map.
    pub fn tail_word_count(&self) -> usize {
        self.tails.len()
    }

    /// Web unigram share `p0(id)`.
    pub fn p0(&self, id: u32) -> f64 {
        let wid = usize::try_from(id)
            .ok()
            .and_then(|idx| self.web_id.get(idx))
            .copied()
            .unwrap_or(NONE);
        if wid == NONE {
            0.0
        } else {
            usize::try_from(wid)
                .ok()
                .and_then(|idx| self.web.p0.get(idx))
                .copied()
                .unwrap_or(0.0)
        }
    }

    /// Unigram count sum over base IDs `[lo, hi)`.
    pub fn count_sum(&self, lo: usize, hi: usize) -> f64 {
        self.fenwick.prefix(hi) - self.fenwick.prefix(lo)
    }

    /// Append up to `limit` highest-scoring base IDs in `[lo, hi)` to `out`.
    pub fn top_k(
        &self,
        lo: usize,
        hi: usize,
        limit: usize,
        heap: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) {
        self.max_tree.top_k(lo, hi, limit, heap, out);
    }

    /// Whether `id` is marked as a trusted real spelling.
    pub fn trusted(&self, id: u32) -> bool {
        usize::try_from(id)
            .ok()
            .and_then(|idx| self.flags.get(idx))
            .is_some_and(|&flag| flag & TRUSTED != 0)
    }

    /// Whether `id` is eligible to be suggested as ghost text.
    pub fn eligible(&self, id: u32) -> bool {
        let Ok(idx) = usize::try_from(id) else {
            return false;
        };
        let flag = self.flags.get(idx).copied().unwrap_or(0);
        if flag & TRUSTED != 0 {
            return true;
        }
        if flag & SHADOWED != 0 {
            return false;
        }
        self.web_id.get(idx).copied().unwrap_or(NONE) != NONE
            || self.raw.get(idx).copied().unwrap_or(0) >= self.params.min_count
    }

    /// Resolve a left-context slot to a vocabulary ID.
    pub fn resolve(&self, slot: ContextSlot, word: &str) -> Option<u32> {
        match slot {
            ContextSlot::None => None,
            ContextSlot::Bos => Some(self.bos),
            ContextSlot::Word => self.vocab.find(word),
        }
    }

    /// Refill the session cache from restored prompt word IDs (oldest first) within bounds.
    ///
    /// Drops any prior session first, keeps only the trailing `session_prompts` entries with
    /// valid in-range vocabulary IDs (`< self.vocab.len()`), truncates each prompt to
    /// `max_prompt_words`, and enforces `max_heap_bytes` before retaining entries (`CS-37`).
    pub fn restore_session(&mut self, prompts: Vec<Vec<u32>>) {
        if self.params.validate().is_err() {
            return;
        }
        self.session = SessionCache::default();
        let capacity = self.params.session_prompts;
        if capacity == 0 {
            return;
        }
        let max_heap = self.params.limits.max_heap_bytes;
        let base_heap = self.heap_bytes();
        let session_budget = max_heap.saturating_sub(base_heap);
        if session_budget == 0 {
            return;
        }
        self.session = SessionCache::from_restored_bounded(
            prompts,
            capacity,
            self.params.limits.max_prompt_words,
            session_budget,
            &self.vocab,
        );
        while self.heap_bytes() > max_heap {
            let mut current = std::mem::take(&mut self.session);
            let popped = current.pop_oldest(&self.vocab);
            self.session = current;
            if !popped {
                self.session = SessionCache::default();
                break;
            }
        }
    }

    /// Follower list of context word `ctx_id`, if any.
    pub fn followers_of(&self, ctx_id: u32) -> Option<&Followers> {
        let slot = usize::try_from(ctx_id)
            .ok()
            .and_then(|idx| self.ctx_slot.get(idx))
            .copied()
            .unwrap_or(NONE);
        if slot == NONE {
            return None;
        }
        usize::try_from(slot)
            .ok()
            .and_then(|idx| self.followers.get(idx))
    }

    /// Web bigram CSR slot of context word `ctx_id`.
    pub fn web_slot_of(&self, ctx_id: u32) -> u32 {
        if ctx_id == self.bos {
            return self.web.slot(self.web.len());
        }
        let wid = usize::try_from(ctx_id)
            .ok()
            .and_then(|idx| self.web_id.get(idx))
            .copied()
            .unwrap_or(NONE);
        if wid == NONE {
            NO_SLOT
        } else {
            usize::try_from(wid).map_or(NO_SLOT, |idx| self.web.slot(idx))
        }
    }

    /// Learn from one submitted prompt, rejecting prompts exceeding configured byte/word caps
    /// fail-closed before allocating (`CS-37`).
    pub fn try_learn(&mut self, prompt: &str) -> Result<(), DevToolsError> {
        self.params.validate()?;
        let limits = self.params.limits;
        if prompt.len() > limits.max_prompt_bytes {
            return Err(budget_exceeded(
                "ngram_prompt_bytes",
                prompt.len(),
                limits.max_prompt_bytes,
            ));
        }
        let words = prose::prose_words(prompt);
        if words.len() > limits.max_prompt_words {
            return Err(budget_exceeded(
                "ngram_prompt_words",
                words.len(),
                limits.max_prompt_words,
            ));
        }
        self.learn_bounded_words(prompt, &words);
        Ok(())
    }

    /// Learn from one submitted prompt within configured resource bounds (`CS-37`).
    pub fn learn(&mut self, prompt: &str) {
        if self.params.validate().is_err() {
            return;
        }
        let limits = self.params.limits;
        if prompt.len() > limits.max_prompt_bytes {
            return;
        }
        let mut words = prose::prose_words(prompt);
        words.truncate(limits.max_prompt_words);
        self.learn_bounded_words(prompt, &words);
    }

    fn learn_bounded_words(&mut self, prompt: &str, words: &[ProseWord]) {
        self.version = self.version.saturating_add(1);
        if words.is_empty() {
            return;
        }
        let typed = prose::is_typed_like(prompt);
        let learnable = typed || prose::is_learnable(prompt);
        let weight = if typed { 1.0 } else { self.params.paste_weight };
        if weight <= 0.0 {
            return;
        }
        let max_word_bytes = self.params.limits.max_word_bytes;
        let max_prompt_words = self.params.limits.max_prompt_words;
        self.scratch.folds.clear();
        let mut session_words = Vec::new();
        let mut pruned_this_prompt = false;

        for span in words {
            let Some(surface) = prompt.get(span.start..span.end) else {
                continue;
            };
            if surface.len() > max_word_bytes {
                continue;
            }
            let mut prev_prev = std::mem::take(&mut self.scratch.prev_prev);
            let mut prev = std::mem::take(&mut self.scratch.prev);
            let ctx = context_before(prompt, span.start, &mut prev_prev, &mut prev);
            let uid = self.event_context(ctx.prev_prev, &prev_prev, &mut pruned_this_prompt);
            let vid = self.event_context(ctx.prev, &prev, &mut pruned_this_prompt);
            self.scratch.prev_prev = prev_prev;
            self.scratch.prev = prev;

            let mut lower = std::mem::take(&mut self.scratch.word);
            lowercase_into(surface, &mut lower);
            let maybe_original = self.try_intern(&lower, &mut pruned_this_prompt);
            self.scratch.word = lower;

            let Some(original) = maybe_original else {
                continue;
            };
            let target = if learnable {
                self.canonical(original)
            } else {
                original
            };
            if target != original {
                self.scratch.folds.push((original, target));
            }
            self.add(uid, vid, surface, target, weight, &mut pruned_this_prompt);

            if learnable {
                if let Ok(target_idx) = usize::try_from(target) {
                    if let Some(raw_slot) = self.raw.get_mut(target_idx) {
                        *raw_slot = raw_slot.saturating_add(1);
                    }
                }
                self.touch_hygiene(target);
                if target != original {
                    if let Ok(orig_idx) = usize::try_from(original) {
                        if let Some(raw_slot) = self.raw.get_mut(orig_idx) {
                            *raw_slot = raw_slot.saturating_add(1);
                        }
                    }
                    self.touch_hygiene(original);
                }
                if self.params.session_prompts > 0 && session_words.len() < max_prompt_words {
                    session_words.push(target);
                }
            }
        }

        if learnable && self.params.session_prompts > 0 && !session_words.is_empty() {
            let capacity = self.params.session_prompts;
            let mut current = std::mem::take(&mut self.session);
            current.push_bounded(session_words, capacity, max_prompt_words, &self.vocab);
            self.session = current;
            while self.heap_bytes() > self.params.limits.max_heap_bytes {
                let mut current = std::mem::take(&mut self.session);
                let popped = current.pop_oldest(&self.vocab);
                self.session = current;
                if !popped {
                    self.session = SessionCache::default();
                    break;
                }
            }
        }
        if self.vocab.overflow_len() >= COMPACT_AT
            && self.projected_compaction_heap() <= self.params.limits.max_heap_bytes
        {
            self.compact();
        }
    }

    /// Probability of observing the typed case tail given `id`.
    pub fn case_prob(&self, id: u32, tail_prefix: &str, plain: bool, prior: f64) -> f64 {
        let count = usize::try_from(id)
            .ok()
            .and_then(|idx| self.count.get(idx))
            .copied()
            .unwrap_or(0.0);
        let mut other = 0.0;
        let mut compatible = 0.0;
        if let Some(tails) = self.tails.get(&id) {
            for (tail, freq) in tails {
                other += *freq;
                if tail.starts_with(tail_prefix) {
                    compatible += *freq;
                }
            }
        }
        if plain {
            compatible += (count - other).max(0.0);
        }
        let strength = self.params.case_strength;
        strength.mul_add(prior, compatible) / (count + strength)
    }

    /// Surface suffix of `id` after `typed`.
    pub fn suffix(&self, id: u32, typed: &str, tail_prefix: &str) -> String {
        let word = self.vocab.word(id);
        let prefix_chars = typed.chars().count();
        let head_end = word
            .char_indices()
            .nth(prefix_chars)
            .map_or(word.len(), |(pos, _)| pos);
        let head_matches = word.get(..head_end) == Some(tail_prefix);
        let mut best: Option<&str> = head_matches.then_some(word);
        let mut best_count = if best.is_some() {
            usize::try_from(id)
                .ok()
                .and_then(|idx| self.count.get(idx))
                .copied()
                .unwrap_or(0.0)
        } else {
            0.0
        };
        if let Some(tails) = self.tails.get(&id) {
            if best.is_some() {
                best_count -= tails.iter().map(|(_, freq)| *freq).sum::<f64>();
            }
            for (tail, freq) in tails {
                if *freq > best_count && tail.starts_with(tail_prefix) {
                    best = Some(tail.as_ref());
                    best_count = *freq;
                }
            }
        }
        if let Some(form) = best {
            return form.chars().skip(prefix_chars).collect();
        }
        plain_suffix(word.get(head_end..).unwrap_or(""), typed, prefix_chars)
    }

    fn try_intern(&mut self, word: &str, pruned: &mut bool) -> Option<u32> {
        if let Some(existing) = self.vocab.find(word) {
            return Some(existing);
        }
        let limits = self.params.limits;
        if word.is_empty()
            || word.len() > limits.max_word_bytes
            || self.learned_vocab_len() >= limits.max_vocab_words
        {
            return None;
        }
        let needed = self.projected_intern_delta(word.len());
        if !self.fits_heap_budget(needed) {
            if !*pruned && !self.tri.is_empty() {
                *pruned = true;
                self.prune_trigrams();
            }
            if !self.fits_heap_budget(self.projected_intern_delta(word.len())) {
                return None;
            }
        }
        let (id, fresh) = self.vocab.intern(word);
        if fresh {
            let trusted = self.web.trusted(word, None);
            self.count.push(0.0);
            self.raw.push(0);
            self.web_id.push(NONE);
            self.flags.push(if trusted { TRUSTED } else { 0 });
            self.ctx_slot.push(NONE);
            self.link_slips(id);
        }
        Some(id)
    }

    fn event_context(&mut self, slot: ContextSlot, word: &str, pruned: &mut bool) -> Option<u32> {
        match slot {
            ContextSlot::None => None,
            ContextSlot::Bos => Some(self.bos),
            ContextSlot::Word => {
                let id = self.try_intern(word, pruned)?;
                Some(
                    self.scratch
                        .folds
                        .iter()
                        .find(|&&(from, _)| from == id)
                        .map_or(id, |&(_, to)| to),
                )
            }
        }
    }

    fn add(
        &mut self,
        prev_prev: Option<u32>,
        prev: Option<u32>,
        surface: &str,
        word_id: u32,
        weight: f64,
        pruned: &mut bool,
    ) {
        if let Ok(idx) = usize::try_from(word_id) {
            if let Some(slot) = self.count.get_mut(idx) {
                *slot += weight;
            }
            self.total += weight;
            if idx < self.vocab.base_len() {
                self.fenwick.add(idx, weight);
                let cnt = self.count.get(idx).copied().unwrap_or(0.0);
                let score = self.params.mu1.mul_add(self.p0(word_id), cnt);
                self.max_tree.set(idx, score);
            }
        }
        self.add_tail(word_id, surface, weight);

        let Some(prev_id) = prev else {
            return;
        };
        let Ok(prev_idx) = usize::try_from(prev_id) else {
            return;
        };
        if !self.add_bigram(prev_idx, word_id, weight) {
            return;
        }

        let Some(prev_prev_id) = prev_prev else {
            return;
        };
        self.add_trigram(prev_prev_id, prev_id, word_id, weight, pruned);
    }

    fn add_bigram(&mut self, prev_idx: usize, word_id: u32, weight: f64) -> bool {
        let limits = self.params.limits;
        let slot = self.ctx_slot.get(prev_idx).copied().unwrap_or(NONE);
        if slot == NONE {
            if self.bigram_count >= limits.max_bigrams {
                return false;
            }
            let growth = vec_push_growth_bytes(
                self.followers.len(),
                self.followers.capacity(),
                size_of::<Followers>(),
            )
            .saturating_add(size_of::<Followers>())
            .saturating_add(48);
            if !self.fits_heap_budget(growth) {
                return false;
            }
            let next_slot = u32::try_from(self.followers.len()).unwrap_or(0);
            let mut list = Followers::default();
            let inserted = list.add(word_id, weight);
            self.followers.push(list);
            if let Some(ctx_entry) = self.ctx_slot.get_mut(prev_idx) {
                *ctx_entry = next_slot;
            }
            if inserted {
                self.bigram_count = self.bigram_count.saturating_add(1);
            }
            return true;
        }
        let Ok(slot_idx) = usize::try_from(slot) else {
            return false;
        };
        let Some(existing_list) = self.followers.get(slot_idx) else {
            return false;
        };
        let pos = existing_list.lower_bound(word_id);
        let already_present = existing_list.ids.get(pos).copied() == Some(word_id);
        if !already_present {
            if self.bigram_count >= limits.max_bigrams {
                return false;
            }
            let growth = existing_list.projected_add_growth();
            if !self.fits_heap_budget(growth) {
                return false;
            }
        }
        if let Some(list) = self.followers.get_mut(slot_idx) {
            if list.add(word_id, weight) {
                self.bigram_count = self.bigram_count.saturating_add(1);
            }
        }
        true
    }

    fn add_trigram(
        &mut self,
        prev_prev_id: u32,
        prev_id: u32,
        word_id: u32,
        weight: f64,
        pruned: &mut bool,
    ) {
        let limits = self.params.limits;
        let pair_key = (u64::from(prev_prev_id) << 32) | u64::from(prev_id);

        if let Some(pair_slot) = self.pairs.get(pair_key) {
            let tri_key = (u64::from(pair_slot) << 32) | u64::from(word_id);
            if self.tri.get(tri_key).is_some() {
                let _ = self.tri.update(tri_key, |slot_val| *slot_val += weight);
                if let Ok(pair) = usize::try_from(pair_slot) {
                    if let Some(total_slot) = self.pair_total.get_mut(pair) {
                        *total_slot += weight;
                    }
                }
                return;
            }
            let growth = self.tri.projected_insert_growth();
            if self.tri.len() >= limits.max_trigrams || !self.fits_heap_budget(growth) {
                if !*pruned && !self.tri.is_empty() {
                    *pruned = true;
                    self.prune_trigrams();
                } else {
                    return;
                }
            }
        }

        // Re-check after any pruning pass.
        if let Some(pair_slot) = self.pairs.get(pair_key) {
            let tri_key = (u64::from(pair_slot) << 32) | u64::from(word_id);
            let exists = self.tri.get(tri_key).is_some();
            if !exists
                && (self.tri.len() >= limits.max_trigrams
                    || !self.fits_heap_budget(self.tri.projected_insert_growth()))
            {
                return;
            }
            let (_, fresh_tri) = self.tri.update(tri_key, |slot_val| *slot_val += weight);
            if let Ok(pair) = usize::try_from(pair_slot) {
                if fresh_tri {
                    if let Some(type_slot) = self.pair_types.get_mut(pair) {
                        *type_slot = type_slot.saturating_add(1);
                    }
                }
                if let Some(total_slot) = self.pair_total.get_mut(pair) {
                    *total_slot += weight;
                }
            }
            return;
        }

        let new_pair_growth = self
            .pairs
            .projected_insert_growth()
            .saturating_add(self.tri.projected_insert_growth())
            .saturating_add(vec_push_growth_bytes(
                self.pair_total.len(),
                self.pair_total.capacity(),
                8,
            ))
            .saturating_add(vec_push_growth_bytes(
                self.pair_types.len(),
                self.pair_types.capacity(),
                4,
            ));
        if self.pair_total.len() >= limits.max_trigram_pairs
            || self.tri.len() >= limits.max_trigrams
            || !self.fits_heap_budget(new_pair_growth)
        {
            if !*pruned && !self.tri.is_empty() {
                *pruned = true;
                self.prune_trigrams();
            }
            let retry_growth = self
                .pairs
                .projected_insert_growth()
                .saturating_add(self.tri.projected_insert_growth())
                .saturating_add(vec_push_growth_bytes(
                    self.pair_total.len(),
                    self.pair_total.capacity(),
                    8,
                ))
                .saturating_add(vec_push_growth_bytes(
                    self.pair_types.len(),
                    self.pair_types.capacity(),
                    4,
                ));
            if self.pair_total.len() >= limits.max_trigram_pairs
                || self.tri.len() >= limits.max_trigrams
                || !self.fits_heap_budget(retry_growth)
            {
                return;
            }
        }

        let Ok(next_pair_id) = u32::try_from(self.pair_total.len()) else {
            return;
        };
        let _ = self
            .pairs
            .update(pair_key, |slot_val| *slot_val = next_pair_id);
        self.pair_total.push(weight);
        self.pair_types.push(1);
        let tri_key = (u64::from(next_pair_id) << 32) | u64::from(word_id);
        let _ = self.tri.update(tri_key, |slot_val| *slot_val += weight);
    }

    fn add_tail(&mut self, word_id: u32, surface: &str, weight: f64) {
        let limits = self.params.limits;
        let mut tail = std::mem::take(&mut self.scratch.tail);
        case_tail_into(surface, &mut tail);
        let word = self.vocab.word(word_id);
        if tail.len() <= limits.max_word_bytes
            && tail != word
            && tail.chars().count() == word.chars().count()
            && tail.to_lowercase() == word
        {
            let tail_entry_bytes = tail.len().saturating_add(24);
            let action = match self.tails.get(&word_id) {
                Some(forms) => {
                    if let Some(pos) = forms
                        .iter()
                        .position(|(form, _)| form.as_ref() == tail.as_str())
                    {
                        TailAction::UpdateExisting(pos)
                    } else if forms.len() < limits.max_tails_per_word {
                        let growth = tail_entry_bytes.saturating_add(vec_push_growth_bytes(
                            forms.len(),
                            forms.capacity(),
                            24,
                        ));
                        if self.fits_heap_budget(growth) {
                            TailAction::PushForm
                        } else {
                            TailAction::Skip
                        }
                    } else if let Some((min_idx, (_, min_weight))) = forms
                        .iter()
                        .enumerate()
                        .min_by(|(_, left), (_, right)| left.1.total_cmp(&right.1))
                    {
                        if weight > *min_weight {
                            TailAction::ReplaceForm(min_idx)
                        } else {
                            TailAction::Skip
                        }
                    } else {
                        TailAction::Skip
                    }
                }
                None => {
                    if self.tails.len() < limits.max_tail_words
                        && self.fits_heap_budget(tail_entry_bytes.saturating_add(72))
                    {
                        TailAction::InsertWord
                    } else {
                        TailAction::Skip
                    }
                }
            };
            match action {
                TailAction::UpdateExisting(pos) => {
                    if let Some(entry) = self
                        .tails
                        .get_mut(&word_id)
                        .and_then(|vec| vec.get_mut(pos))
                    {
                        entry.1 += weight;
                    }
                }
                TailAction::PushForm => {
                    if let Some(forms) = self.tails.get_mut(&word_id) {
                        forms.push((tail.as_str().into(), weight));
                    }
                }
                TailAction::ReplaceForm(min_idx) => {
                    if let Some(slot) = self
                        .tails
                        .get_mut(&word_id)
                        .and_then(|vec| vec.get_mut(min_idx))
                    {
                        *slot = (tail.as_str().into(), weight);
                    }
                }
                TailAction::InsertWord => {
                    self.tails
                        .insert(word_id, vec![(tail.as_str().into(), weight)]);
                }
                TailAction::Skip => {}
            }
        }
        self.scratch.tail = tail;
    }
}

enum TailAction {
    UpdateExisting(usize),
    PushForm,
    ReplaceForm(usize),
    InsertWord,
    Skip,
}
