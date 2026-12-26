//! Personal interpolated absolute-discounting word trigram model state.
//!
//! Pure Rust, 100% instance-scoped (`CS-21`), zero Apple `AppKit` FFI (`CS-22`), with
//! vocabulary hygiene (Damerau-1 canonicalization and habitual slip shadowing).

use std::sync::Arc;

use crate::predict::{
    hygiene::{for_each_neighbour, for_each_slip},
    params::{NgramParams, SessionCache, plain_suffix},
    prose,
    structures::{FastMap, Fenwick, Followers, IdTable, MaxTree},
    text::{BOS, ContextSlot, case_tail_into, context_before, lowercase_into},
    vocab::Vocab,
    web::{NO_SLOT, WebPrior},
};

/// Sentinel ID meaning absent / unresolved.
pub const NONE: u32 = u32::MAX;

/// Flag: trusted real spelling (dictionary or frequent web word).
const TRUSTED: u8 = 1;

/// Flag: habitual slip of a real word the user types; suppressed from suggestions.
const SHADOWED: u8 = 2;

/// Flag: another misspelling in the vocabulary is one slip away from this word.
const WATCH: u8 = 4;

/// Words shorter than this (in Unicode scalars) are never folded or shadowed.
const HYGIENE_MIN_CHARS: usize = 5;

/// Overflow size triggering vocabulary compaction into the sorted base.
const COMPACT_AT: usize = 4_096;

#[derive(Default)]
struct LearnScratch {
    chars: Vec<char>,
    buf: String,
    found: Vec<u32>,
    prev_prev: String,
    prev: String,
    word: String,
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
    flags: Vec<u8>,
    pub ctx_slot: Vec<u32>,
    pub followers: Vec<Followers>,
    pub total: f64,
    pub web_to_id: Vec<u32>,
    fenwick: Fenwick,
    max_tree: MaxTree,
    pub pairs: IdTable<u32>,
    pub pair_total: Vec<f64>,
    pub pair_types: Vec<u32>,
    pub tri: IdTable<f64>,
    pub tails: FastMap<u32, Vec<(Box<str>, f64)>>,
    pub session: SessionCache,
    pub bos: u32,
    pub version: u64,
    scratch: LearnScratch,
}

impl NgramModel {
    /// Construct a fresh model seeded with `web` and the sentence-start pseudo-word.
    pub fn new(params: NgramParams, web: Arc<WebPrior>) -> Self {
        Self::with_words(params, web, Vec::new())
    }

    /// Construct a model whose sorted base holds `web`, `BOS`, and `extra`.
    pub fn with_words(params: NgramParams, web: Arc<WebPrior>, mut extra: Vec<&str>) -> Self {
        extra.push(BOS);
        extra.retain(|word| web.words.find(word).is_none());
        extra.sort_unstable();
        extra.dedup();
        let mut web_words = (0..web.len()).map(|idx| web.words.get(idx)).peekable();
        let mut extra_words = extra.into_iter().peekable();
        let merged = std::iter::from_fn(|| match (web_words.peek(), extra_words.peek()) {
            (Some(web_word), Some(ext_word)) if ext_word < web_word => extra_words.next(),
            (Some(_), _) => web_words.next(),
            (None, _) => extra_words.next(),
        });
        let vocab = Vocab::from_sorted(merged);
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
            pairs: IdTable::with_capacity(256),
            pair_total: Vec::new(),
            pair_types: Vec::new(),
            tri: IdTable::with_capacity(256),
            tails: FastMap::default(),
            session: SessionCache::default(),
            bos,
            version: 0,
            scratch: LearnScratch::default(),
        };
        model.rebuild_ranges();
        model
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

    /// Rebuild Fenwick and max segment trees over the sorted vocabulary base.
    pub fn rebuild_ranges(&mut self) {
        let base = self.vocab.base_len();
        self.fenwick =
            Fenwick::new((0..base).map(|idx| self.count.get(idx).copied().unwrap_or(0.0)));
        let mu1 = self.params.mu1;
        let scores: Vec<f64> = (0..base)
            .map(|idx| {
                let id = u32::try_from(idx).unwrap_or(0);
                let cnt = self.count.get(idx).copied().unwrap_or(0.0);
                mu1.mul_add(self.p0(id), cnt)
            })
            .collect();
        self.max_tree = MaxTree::new(scores);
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

    /// Refill the session cache from restored prompt word IDs (oldest first).
    pub fn restore_session(&mut self, prompts: Vec<Vec<u32>>) {
        let mut session = SessionCache::default();
        for prompt in prompts {
            session.push(prompt, self.params.session_prompts, &self.vocab);
        }
        self.session = session;
    }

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

    /// Learn from one submitted prompt.
    pub fn learn(&mut self, prompt: &str) {
        self.version = self.version.saturating_add(1);
        let words = prose::prose_words(prompt);
        if words.is_empty() {
            return;
        }
        let typed = prose::is_typed_like(prompt);
        let learnable = typed || prose::is_learnable(prompt);
        let weight = if typed { 1.0 } else { self.params.paste_weight };
        if weight <= 0.0 {
            return;
        }
        self.scratch.folds.clear();
        let mut session_words = Vec::new();

        for span in &words {
            let Some(surface) = prompt.get(span.start..span.end) else {
                continue;
            };
            let mut prev_prev = std::mem::take(&mut self.scratch.prev_prev);
            let mut prev = std::mem::take(&mut self.scratch.prev);
            let ctx = context_before(prompt, span.start, &mut prev_prev, &mut prev);
            let uid = self.event_context(ctx.prev_prev, &prev_prev);
            let vid = self.event_context(ctx.prev, &prev);
            self.scratch.prev_prev = prev_prev;
            self.scratch.prev = prev;

            let mut lower = std::mem::take(&mut self.scratch.word);
            lowercase_into(surface, &mut lower);
            let original = self.intern(&lower);
            self.scratch.word = lower;

            let target = if learnable {
                self.canonical(original)
            } else {
                original
            };
            if target != original {
                self.scratch.folds.push((original, target));
            }
            self.add(uid, vid, surface, target, weight);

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
                session_words.push(target);
            }
        }

        if learnable {
            let capacity = self.params.session_prompts;
            let mut current = std::mem::take(&mut self.session);
            current.push(session_words, capacity, &self.vocab);
            self.session = current;
        }
        if self.vocab.overflow_len() >= COMPACT_AT {
            self.compact();
        }
    }

    /// Fold overflow words back into the sorted base and renumber all tables.
    pub fn compact(&mut self) {
        let (vocab, remap) = self.vocab.compacted();
        let new_len = vocab.len();
        self.raw = permute_vec(&self.raw, &remap, new_len, 0);
        self.web_id = permute_vec(&self.web_id, &remap, new_len, NONE);
        self.ctx_slot = permute_vec(&self.ctx_slot, &remap, new_len, NONE);
        self.count = permute_vec(&self.count, &remap, new_len, 0.0);
        self.flags = permute_vec(&self.flags, &remap, new_len, 0);

        for word_id in &mut self.web_to_id {
            if *word_id != NONE {
                if let Some(&mapped) = usize::try_from(*word_id)
                    .ok()
                    .and_then(|idx| remap.get(idx))
                {
                    *word_id = mapped;
                }
            }
        }
        if let Some(&mapped_bos) = usize::try_from(self.bos)
            .ok()
            .and_then(|idx| remap.get(idx))
        {
            self.bos = mapped_bos;
        }

        let mut order = Vec::new();
        for list in &mut self.followers {
            order.clear();
            for (&old_id, &cnt) in list.ids.iter().zip(&list.counts) {
                if let Some(&mapped) = usize::try_from(old_id).ok().and_then(|idx| remap.get(idx)) {
                    order.push((mapped, cnt));
                }
            }
            order.sort_unstable_by_key(|&(id, _)| id);
            list.ids.clear();
            list.counts.clear();
            for &(id, cnt) in &order {
                list.ids.push(id);
                list.counts.push(cnt);
            }
        }

        let mut pairs = IdTable::with_capacity(self.pairs.len());
        for (key, pair_idx) in self.pairs.iter() {
            let old_u = usize::try_from(key >> 32).unwrap_or(0);
            let old_v = usize::try_from(key & 0xffff_ffff).unwrap_or(0);
            if let (Some(&new_u), Some(&new_v)) = (remap.get(old_u), remap.get(old_v)) {
                let new_key = (u64::from(new_u) << 32) | u64::from(new_v);
                pairs.update(new_key, |slot| *slot = pair_idx);
            }
        }
        self.pairs = pairs;

        let mut tri = IdTable::with_capacity(self.tri.len());
        for (key, cnt) in self.tri.iter() {
            let old_w = usize::try_from(key & 0xffff_ffff).unwrap_or(0);
            if let Some(&new_w) = remap.get(old_w) {
                let new_key = (key & !0xffff_ffff) | u64::from(new_w);
                tri.update(new_key, |slot| *slot = cnt);
            }
        }
        self.tri = tri;

        self.tails = std::mem::take(&mut self.tails)
            .into_iter()
            .filter_map(|(old_id, forms)| {
                let mapped = usize::try_from(old_id)
                    .ok()
                    .and_then(|idx| remap.get(idx))?;
                Some((*mapped, forms))
            })
            .collect();
        self.vocab = vocab;
        let mut session = std::mem::take(&mut self.session);
        session.remap(&remap, &self.vocab);
        self.session = session;
        self.rebuild_ranges();
        self.version = self.version.saturating_add(1);
    }

    /// Prune paste-only trigrams (weighted count `< 1.0`) and empty trigram contexts.
    pub fn prune_trigrams(&mut self) {
        let mut renumber = vec![NONE; self.pair_total.len()];
        let mut totals = Vec::new();
        let mut types = Vec::new();
        let kept = self.tri.iter().filter(|&(_, cnt)| cnt >= 1.0).count();
        let mut tri = IdTable::with_capacity(kept);

        for (key, cnt) in self.tri.iter().filter(|&(_, cnt)| cnt >= 1.0) {
            let Ok(pair_idx) = usize::try_from(key >> 32) else {
                continue;
            };
            let current_new = renumber.get(pair_idx).copied().unwrap_or(NONE);
            let mapped_pair = if current_new == NONE {
                let next_id = u32::try_from(totals.len()).unwrap_or(0);
                if let Some(slot) = renumber.get_mut(pair_idx) {
                    *slot = next_id;
                }
                totals.push(self.pair_total.get(pair_idx).copied().unwrap_or(0.0));
                types.push(self.pair_types.get(pair_idx).copied().unwrap_or(0));
                next_id
            } else {
                current_new
            };
            let new_key = (u64::from(mapped_pair) << 32) | (key & 0xffff_ffff);
            tri.update(new_key, |slot| *slot = cnt);
        }

        self.tri = tri;
        self.pair_total = totals;
        self.pair_types = types;
        let mut pairs = IdTable::with_capacity(self.pair_total.len());
        for (key, pair_idx) in self.pairs.iter() {
            if let Ok(idx) = usize::try_from(pair_idx) {
                let mapped = renumber.get(idx).copied().unwrap_or(NONE);
                if mapped != NONE {
                    pairs.update(key, |slot| *slot = mapped);
                }
            }
        }
        self.pairs = pairs;
        self.version = self.version.saturating_add(1);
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

    /// Estimated heap bytes held by the learned model (excluding shared [`WebPrior`]).
    pub fn heap_bytes(&self) -> usize {
        let per_id = self
            .count
            .capacity()
            .saturating_mul(8)
            .saturating_add(self.raw.capacity().saturating_mul(4))
            .saturating_add(self.web_id.capacity().saturating_mul(4))
            .saturating_add(self.flags.capacity())
            .saturating_add(self.ctx_slot.capacity().saturating_mul(4))
            .saturating_add(self.web_to_id.capacity().saturating_mul(4));
        let followers: usize = self
            .followers
            .iter()
            .map(|list| list.heap_bytes().saturating_add(size_of::<Followers>()))
            .sum();
        let tails: usize = self
            .tails
            .values()
            .map(|forms| {
                forms
                    .iter()
                    .map(|(form, _)| form.len().saturating_add(24))
                    .sum::<usize>()
                    .saturating_add(48)
            })
            .sum();
        per_id
            .saturating_add(self.vocab.heap_bytes())
            .saturating_add(followers)
            .saturating_add(self.fenwick.heap_bytes())
            .saturating_add(self.max_tree.heap_bytes())
            .saturating_add(self.pairs.heap_bytes())
            .saturating_add(self.pair_total.capacity().saturating_mul(8))
            .saturating_add(self.pair_types.capacity().saturating_mul(4))
            .saturating_add(self.tri.heap_bytes())
            .saturating_add(tails)
    }

    fn intern(&mut self, word: &str) -> u32 {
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
        id
    }

    fn link_slips(&mut self, id: u32) {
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

    fn touch_hygiene(&mut self, id: u32) {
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

    fn canonical(&mut self, id: u32) -> u32 {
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

    fn event_context(&mut self, slot: ContextSlot, word: &str) -> Option<u32> {
        match slot {
            ContextSlot::None => None,
            ContextSlot::Bos => Some(self.bos),
            ContextSlot::Word => {
                let id = self.intern(word);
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
        let mut slot = self.ctx_slot.get(prev_idx).copied().unwrap_or(NONE);
        if slot == NONE {
            slot = u32::try_from(self.followers.len()).unwrap_or(0);
            self.followers.push(Followers::default());
            if let Some(ctx_entry) = self.ctx_slot.get_mut(prev_idx) {
                *ctx_entry = slot;
            }
        }
        if let Ok(slot_idx) = usize::try_from(slot) {
            if let Some(list) = self.followers.get_mut(slot_idx) {
                list.add(word_id, weight);
            }
        }

        let Some(prev_prev_id) = prev_prev else {
            return;
        };
        let pair_key = (u64::from(prev_prev_id) << 32) | u64::from(prev_id);
        let next_pair_id = u32::try_from(self.pair_total.len()).unwrap_or(0);
        let (pair_slot, fresh_pair) = self.pairs.update(pair_key, |slot_val| {
            if *slot_val == 0 && self.pair_total.is_empty() {
                *slot_val = 0;
            }
        });
        let pair = if fresh_pair {
            self.pairs
                .update(pair_key, |slot_val| *slot_val = next_pair_id);
            self.pair_total.push(0.0);
            self.pair_types.push(0);
            usize::try_from(next_pair_id).unwrap_or(0)
        } else {
            usize::try_from(pair_slot).unwrap_or(0)
        };

        let tri_key = (u64::try_from(pair).unwrap_or(0) << 32) | u64::from(word_id);
        let (_, fresh_tri) = self.tri.update(tri_key, |slot_val| *slot_val += weight);
        if fresh_tri {
            if let Some(type_slot) = self.pair_types.get_mut(pair) {
                *type_slot = type_slot.saturating_add(1);
            }
        }
        if let Some(total_slot) = self.pair_total.get_mut(pair) {
            *total_slot += weight;
        }
    }

    fn add_tail(&mut self, word_id: u32, surface: &str, weight: f64) {
        let mut tail = std::mem::take(&mut self.scratch.tail);
        case_tail_into(surface, &mut tail);
        let word = self.vocab.word(word_id);
        if tail != word
            && tail.chars().count() == word.chars().count()
            && tail.to_lowercase() == word
        {
            let tails = self.tails.entry(word_id).or_default();
            if let Some(entry) = tails
                .iter_mut()
                .find(|(form, _)| form.as_ref() == tail.as_str())
            {
                entry.1 += weight;
            } else {
                tails.push((tail.as_str().into(), weight));
            }
        }
        self.scratch.tail = tail;
    }
}

fn permute_vec<T: Copy>(values: &[T], remap: &[u32], new_len: usize, fill: T) -> Vec<T> {
    let mut next = vec![fill; new_len];
    for (old_idx, &value) in values.iter().enumerate() {
        if let Some(new_idx) = remap
            .get(old_idx)
            .and_then(|&mapped| usize::try_from(mapped).ok())
        {
            if let Some(slot) = next.get_mut(new_idx) {
                *slot = value;
            }
        }
    }
    next
}
