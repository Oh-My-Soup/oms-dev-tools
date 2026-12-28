//! Prefix-constrained completion ranking with prompt-local and session caches.

use crate::{
    num::usize_to_f64,
    predict::{
        limits::{MAX_CACHE_WINDOW, MAX_MODEL_WORD_BYTES},
        model::{NONE, NgramModel},
        params::plain_suffix,
        prose::is_letter,
        structures::Followers,
        text::{
            ContextSlot, LeftContext, case_tail_into, context_before_bounded, context_tail_bytes,
            lowercase_into,
        },
        web::NO_SLOT,
    },
};

struct QueryContext<'model> {
    followers: Option<&'model Followers>,
    cv: f64,
    tv: f64,
    pair: u32,
    cuv: f64,
    tuv: f64,
    web_slot: u32,
    web_s: f64,
}

#[derive(Clone, Copy, Default)]
struct Candidate {
    id: u32,
    span: (u32, u32),
    c2: f64,
    pw: f64,
    c3: f64,
    cache: f64,
    session: f64,
    score: f64,
}

#[derive(Clone, Copy)]
enum Pick {
    Word(u32),
    Local(u32, u32),
}

/// Query scratch reused across consecutive keystrokes of one word.
pub struct QueryState {
    before_tail: String,
    tail_truncated: bool,
    version: u64,
    window: String,
    cache_offset: usize,
    cached_cache_enabled: bool,
    cached_cache_window: usize,
    cached_max_word_bytes: usize,
    prev_prev: String,
    prev: String,
    context: LeftContext,
    cands: Vec<Candidate>,
    stamp: Vec<u32>,
    slot: Vec<u32>,
    epoch: u32,
    heap: Vec<u32>,
    top: Vec<u32>,
    tail: String,
    key_buf: String,
    cache_prev_prev: String,
    cache_prev: String,
}

impl Default for QueryState {
    fn default() -> Self {
        Self {
            before_tail: String::new(),
            tail_truncated: false,
            version: u64::MAX,
            window: String::new(),
            cache_offset: 0,
            cached_cache_enabled: false,
            cached_cache_window: 0,
            cached_max_word_bytes: 0,
            prev_prev: String::new(),
            prev: String::new(),
            context: LeftContext {
                prev_prev: ContextSlot::None,
                prev: ContextSlot::None,
            },
            cands: Vec::new(),
            stamp: Vec::new(),
            slot: Vec::new(),
            epoch: 0,
            heap: Vec::new(),
            top: Vec::new(),
            tail: String::new(),
            key_buf: String::new(),
            cache_prev_prev: String::new(),
            cache_prev: String::new(),
        }
    }
}

fn lowercase_aligned(text: &str, out: &mut String) {
    out.clear();
    for ch in text.chars() {
        let mut lower = ch.to_lowercase();
        match (lower.next(), lower.next()) {
            (Some(single), None) if single.len_utf8() == ch.len_utf8() => out.push(single),
            _ => out.push(ch),
        }
    }
}

fn is_word_code(ch: char) -> bool {
    ch == '\'' || is_letter(ch)
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    while index < text.len() && !text.is_char_boundary(index) {
        index = index.saturating_add(1);
    }
    index
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    while index > 0 && !text.is_char_boundary(index) {
        index = index.saturating_sub(1);
    }
    index
}

/// Return the trailing slice of `text` containing at most `max_bytes` UTF-8 bytes on a valid
/// character boundary without allocating.
pub(crate) fn trailing_window(text: &str, max_bytes: usize) -> &str {
    let start = ceil_char_boundary(text, text.len().saturating_sub(max_bytes));
    text.get(start..).unwrap_or("")
}

/// Return the leading slice of `text` containing at most `max_bytes` UTF-8 bytes on a valid
/// character boundary without allocating.
pub(crate) fn leading_window(text: &str, max_bytes: usize) -> &str {
    let end = floor_char_boundary(text, max_bytes);
    text.get(..end).unwrap_or("")
}

fn effective_max_word_bytes(model: &NgramModel) -> usize {
    model
        .params
        .limits
        .max_word_bytes
        .clamp(4, MAX_MODEL_WORD_BYTES)
        .max(model.web.max_word_bytes())
}

impl QueryState {
    /// Heap bytes held by query scratch buffers.
    pub const fn heap_bytes(&self) -> usize {
        self.before_tail
            .capacity()
            .saturating_add(self.window.capacity())
            .saturating_add(self.prev_prev.capacity())
            .saturating_add(self.prev.capacity())
            .saturating_add(self.cands.capacity().saturating_mul(size_of::<Candidate>()))
            .saturating_add(self.stamp.capacity().saturating_mul(4))
            .saturating_add(self.slot.capacity().saturating_mul(4))
            .saturating_add(self.heap.capacity().saturating_mul(4))
            .saturating_add(self.top.capacity().saturating_mul(4))
            .saturating_add(self.tail.capacity())
            .saturating_add(self.key_buf.capacity())
            .saturating_add(self.cache_prev_prev.capacity())
            .saturating_add(self.cache_prev.capacity())
    }

    fn load(&mut self, model: &NgramModel, before: &str) {
        let max_word_bytes = effective_max_word_bytes(model);
        let cache_enabled = model.params.cache_weight > 0.0;
        let effective_cache_window = if cache_enabled {
            model.params.cache_window.min(MAX_CACHE_WINDOW)
        } else {
            0
        };
        let retained_bytes = effective_cache_window.max(context_tail_bytes(max_word_bytes));
        let tail_start = ceil_char_boundary(before, before.len().saturating_sub(retained_bytes));
        let tail_truncated = tail_start > 0;
        let tail_slice = before.get(tail_start..).unwrap_or("");

        if self.stamp.len() < model.vocab.len() {
            self.stamp.resize(model.vocab.len(), 0);
            self.slot.resize(model.vocab.len(), 0);
        }
        if self.version == model.version
            && self.tail_truncated == tail_truncated
            && self.cached_cache_enabled == cache_enabled
            && self.cached_cache_window == effective_cache_window
            && self.cached_max_word_bytes == max_word_bytes
            && self.before_tail == tail_slice
        {
            return;
        }

        self.before_tail.clear();
        self.before_tail.push_str(tail_slice);
        self.tail_truncated = tail_truncated;
        self.version = model.version;
        self.cached_cache_enabled = cache_enabled;
        self.cached_cache_window = effective_cache_window;
        self.cached_max_word_bytes = max_word_bytes;
        self.context = context_before_bounded(
            tail_slice,
            tail_slice.len(),
            tail_truncated,
            max_word_bytes,
            &mut self.prev_prev,
            &mut self.prev,
        );
        let cache_offset = ceil_char_boundary(
            tail_slice,
            tail_slice.len().saturating_sub(effective_cache_window),
        );
        self.cache_offset = cache_offset;
        if cache_enabled && effective_cache_window > 0 {
            lowercase_aligned(
                tail_slice.get(cache_offset..).unwrap_or(""),
                &mut self.window,
            );
        } else {
            self.window.clear();
        }
    }

    /// Rank and return the best completion suffix and posterior confidence for `(before, prefix)`.
    pub fn complete(
        &mut self,
        model: &NgramModel,
        before: &str,
        prefix: &str,
    ) -> Option<(String, f64)> {
        let max_word_bytes = effective_max_word_bytes(model);
        let max_candidate_bytes = if model.params.cache_weight > 0.0 {
            max_word_bytes.max(model.params.cache_window.min(MAX_CACHE_WINDOW))
        } else {
            max_word_bytes
        };
        if prefix.is_empty() || prefix.len() > max_candidate_bytes.saturating_mul(4) {
            return None;
        }
        let prefix_chars = prefix.chars().count();
        if prefix_chars == 0 || prefix_chars >= max_candidate_bytes {
            return None;
        }
        lowercase_into(prefix, &mut self.key_buf);
        if self.key_buf.chars().count() != prefix_chars {
            return None;
        }
        self.load(model, before);
        let key = std::mem::take(&mut self.key_buf);
        let ranked = self.rank(model, &key, prefix);
        let result = ranked.and_then(|(pick, confidence)| {
            let suffix = self.suffix(model, pick, prefix, &key);
            (!suffix.is_empty()).then_some((suffix, confidence))
        });
        self.key_buf = key;
        result
    }

    fn suffix(&mut self, model: &NgramModel, pick: Pick, typed: &str, key: &str) -> String {
        case_tail_into(typed, &mut self.tail);
        let prefix_chars = typed.chars().count();
        match pick {
            Pick::Word(id) => model.suffix(id, typed, &self.tail),
            Pick::Local(start_u32, end_u32) => {
                let start_rel = usize::try_from(start_u32).unwrap_or(0);
                let end_rel = usize::try_from(end_u32).unwrap_or(start_rel);
                let start_in_tail = start_rel.saturating_add(self.cache_offset);
                let end_in_tail = end_rel.saturating_add(self.cache_offset);
                if let Some(surface) = self.before_tail.get(start_in_tail..end_in_tail) {
                    let mut form = String::new();
                    case_tail_into(surface, &mut form);
                    if form.starts_with(self.tail.as_str()) {
                        return form.chars().skip(prefix_chars).collect();
                    }
                }
                let word = self.window.get(start_rel..end_rel).unwrap_or("");
                let rest = word.get(key.len().min(word.len())..).unwrap_or("");
                plain_suffix(rest, typed, prefix_chars)
            }
        }
    }

    fn context_stats<'model>(&self, model: &'model NgramModel) -> QueryContext<'model> {
        let vid = model.resolve(self.context.prev, &self.prev);
        let followers = vid.and_then(|ctx_v| model.followers_of(ctx_v));
        let pair = match (vid, model.resolve(self.context.prev_prev, &self.prev_prev)) {
            (Some(ctx_v), Some(ctx_u)) => model
                .pairs
                .get((u64::from(ctx_u) << 32) | u64::from(ctx_v))
                .unwrap_or(NONE),
            _ => NONE,
        };
        let web_slot = match vid {
            Some(ctx_v) if model.params.web_bigram > 0.0 => model.web_slot_of(ctx_v),
            _ => NO_SLOT,
        };
        let pair_idx = usize::try_from(pair).ok();
        let web_s = if web_slot == NO_SLOT {
            0.0
        } else {
            usize::try_from(web_slot)
                .ok()
                .and_then(|idx| model.web.covered.get(idx))
                .copied()
                .unwrap_or(0.0)
                * model.params.web_bigram
        };
        QueryContext {
            followers,
            cv: followers.map_or(0.0, |list| list.total),
            tv: followers.map_or(0.0, |list| usize_to_f64(list.types())),
            pair,
            cuv: if pair == NONE {
                0.0
            } else {
                pair_idx
                    .and_then(|idx| model.pair_total.get(idx))
                    .copied()
                    .unwrap_or(0.0)
            },
            tuv: if pair == NONE {
                0.0
            } else {
                pair_idx
                    .and_then(|idx| model.pair_types.get(idx))
                    .copied()
                    .map_or(0.0, f64::from)
            },
            web_slot,
            web_s,
        }
    }

    fn candidate(
        &mut self,
        model: &NgramModel,
        ctx: &QueryContext<'_>,
        id: u32,
        c2: Option<f64>,
        pw: Option<f64>,
    ) -> usize {
        let Ok(idx) = usize::try_from(id) else {
            return 0;
        };
        if self.stamp.get(idx).copied() == Some(self.epoch) {
            return self
                .slot
                .get(idx)
                .and_then(|&slot| usize::try_from(slot).ok())
                .unwrap_or(0);
        }
        let c2_val = c2.unwrap_or_else(|| ctx.followers.map_or(0.0, |list| list.count(id)));
        let pw_val = pw.unwrap_or_else(|| {
            if ctx.web_slot == NO_SLOT {
                0.0
            } else {
                web_prob(model, ctx.web_slot, id)
            }
        });
        let c3_val = if ctx.pair != NONE && c2_val > 0.0 {
            model
                .tri
                .get((u64::from(ctx.pair) << 32) | u64::from(id))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        if let Some(stamp_slot) = self.stamp.get_mut(idx) {
            *stamp_slot = self.epoch;
        }
        let cand_idx = self.cands.len();
        if let Some(slot_entry) = self.slot.get_mut(idx) {
            *slot_entry = u32::try_from(cand_idx).unwrap_or(0);
        }
        self.cands.push(Candidate {
            id,
            c2: c2_val,
            pw: pw_val,
            c3: c3_val,
            ..Candidate::default()
        });
        cand_idx
    }

    fn next_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
        self.cands.clear();
    }

    fn rank(&mut self, model: &NgramModel, key: &str, typed: &str) -> Option<(Pick, f64)> {
        let params = &model.params;
        self.next_epoch();
        let ctx = self.context_stats(model);
        let (lo, hi) = model.vocab.base_range(key);
        let (web_lo, web_hi) = model.web.words.range(key);

        let mut disc2 = 0.0;
        let mut sum_pw = 0.0;
        let mut disc3 = 0.0;

        let (mut hist_idx, hist_end) = ctx.followers.map_or((0, 0), |list| {
            let lo_u32 = u32::try_from(lo).unwrap_or(u32::MAX);
            let hi_u32 = u32::try_from(hi).unwrap_or(u32::MAX);
            (list.lower_bound(lo_u32), list.lower_bound(hi_u32))
        });
        let (mut web_idx, web_end) = if ctx.web_slot == NO_SLOT {
            (0, 0)
        } else {
            let wlo_u32 = u32::try_from(web_lo).unwrap_or(u32::MAX);
            let whi_u32 = u32::try_from(web_hi).unwrap_or(u32::MAX);
            (
                model.web.lower_row(ctx.web_slot, wlo_u32),
                model.web.lower_row(ctx.web_slot, whi_u32),
            )
        };

        while hist_idx < hist_end || web_idx < web_end {
            let id_hist = if hist_idx < hist_end {
                ctx.followers
                    .and_then(|list| list.ids.get(hist_idx).copied())
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            let id_web = if web_idx < web_end {
                model
                    .web
                    .follower
                    .get(web_idx)
                    .and_then(|&fol| usize::try_from(fol).ok())
                    .and_then(|idx| model.web_to_id.get(idx).copied())
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            let id = id_hist.min(id_web);
            if id == u32::MAX {
                break;
            }
            let c2 = if id_hist == id {
                let cnt = ctx
                    .followers
                    .and_then(|list| list.counts.get(hist_idx).copied())
                    .unwrap_or(0.0);
                hist_idx = hist_idx.saturating_add(1);
                cnt
            } else {
                0.0
            };
            let pw = if id_web == id {
                let prob = model.web.prob.get(web_idx).copied().unwrap_or(0.0);
                web_idx = web_idx.saturating_add(1);
                prob
            } else {
                0.0
            };
            let pos = self.candidate(model, &ctx, id, Some(c2), Some(pw));
            let c3 = self.cands.get(pos).map_or(0.0, |cand| cand.c3);
            disc2 += (c2 - params.d2).max(0.0);
            sum_pw += pw;
            disc3 += (c3 - params.d3).max(0.0);
        }

        if let Some(list) = ctx.followers {
            let base_u32 = u32::try_from(model.vocab.base_len()).unwrap_or(u32::MAX);
            for pos in list.lower_bound(base_u32)..list.ids.len() {
                let Some(&id) = list.ids.get(pos) else {
                    continue;
                };
                if !model.vocab.word(id).starts_with(key) {
                    continue;
                }
                let c2 = list.counts.get(pos).copied().unwrap_or(0.0);
                let slot = self.candidate(model, &ctx, id, Some(c2), Some(0.0));
                let c3 = self.cands.get(slot).map_or(0.0, |cand| cand.c3);
                disc2 += (c2 - params.d2).max(0.0);
                disc3 += (c3 - params.d3).max(0.0);
            }
        }

        self.top.clear();
        model.top_k(lo, hi, params.top_k, &mut self.heap, &mut self.top);
        let top_len = self.top.len();
        for idx in 0..top_len {
            if let Some(&id) = self.top.get(idx) {
                self.candidate(model, &ctx, id, None, None);
            }
        }

        let mut sum_c1 = model.count_sum(lo, hi);
        for &id in model.vocab.overflow_range(key) {
            sum_c1 += usize::try_from(id)
                .ok()
                .and_then(|idx| model.count.get(idx))
                .copied()
                .unwrap_or(0.0);
            self.candidate(model, &ctx, id, None, None);
        }
        let unigram_web_mass = model.web.p0_cum.get(web_hi).copied().unwrap_or(0.0)
            - model.web.p0_cum.get(web_lo).copied().unwrap_or(0.0);
        let mass = interp(model, &ctx, sum_c1, unigram_web_mass, sum_pw, disc2, disc3);

        let cache_mass = if params.cache_weight > 0.0 {
            self.scan_cache(model, &ctx, key)
        } else {
            0.0
        };
        let mut session_mass = 0.0;
        if params.session_weight > 0.0 {
            for &(id, cnt) in model.session.range(key, &model.vocab) {
                session_mass += f64::from(cnt);
                let known = usize::try_from(id)
                    .ok()
                    .and_then(|idx| self.stamp.get(idx))
                    .copied()
                    == Some(self.epoch);
                if known || (model.eligible(id) && model.vocab.word(id) != key) {
                    let pos = self.candidate(model, &ctx, id, None, None);
                    if let Some(cand) = self.cands.get_mut(pos) {
                        cand.session = f64::from(cnt);
                    }
                }
            }
        }

        case_tail_into(typed, &mut self.tail);
        let plain = self.tail == key;
        let prior = if plain {
            params.case_prior
        } else {
            1.0 - params.case_prior
        };
        let mut case_mass = prior * mass;
        let mut score_sum = 0.0;
        for cand in &mut self.cands {
            if cand.id == NONE {
                continue;
            }
            let raw = chain_score(model, &ctx, cand);
            let case_p = model.case_prob(cand.id, &self.tail, plain, prior);
            case_mass = raw.mul_add(case_p - prior, case_mass);
            cand.score = raw * case_p;
            score_sum += cand.score;
        }
        let denom_mass = case_mass.max(score_sum);
        let norm = params
            .session_weight
            .mul_add(session_mass, params.cache_weight.mul_add(cache_mass, 1.0));

        let mut best: Option<(Candidate, f64)> = None;
        for &cand in &self.cands {
            let post = if denom_mass > 0.0 {
                cand.score / denom_mass
            } else {
                0.0
            };
            let value = params
                .session_weight
                .mul_add(cand.session, params.cache_weight.mul_add(cand.cache, post))
                / norm;
            let word = if cand.id == NONE {
                let start = usize::try_from(cand.span.0).unwrap_or(0);
                let end = usize::try_from(cand.span.1).unwrap_or(start);
                self.window.get(start..end).unwrap_or("")
            } else {
                model.vocab.word(cand.id)
            };
            if word.len() == key.len() {
                continue;
            }
            if cand.id != NONE && cand.cache == 0.0 && !model.eligible(cand.id) {
                continue;
            }
            if value > best.map_or(0.0, |(_, score)| score) {
                best = Some((cand, value));
            }
        }

        let (winner, confidence) = best?;
        let pick = if winner.id == NONE {
            Pick::Local(winner.span.0, winner.span.1)
        } else {
            Pick::Word(winner.id)
        };
        Some((pick, confidence))
    }

    fn scan_cache(&mut self, model: &NgramModel, ctx: &QueryContext<'_>, key: &str) -> f64 {
        let params = &model.params;
        let window = std::mem::take(&mut self.window);
        let total = window.len();
        let mut mass = 0.0;
        let mut limit = total;

        while let Some(idx) = window.get(..limit).and_then(|prefix| prefix.rfind(key)) {
            let boundary = window
                .get(..idx)
                .and_then(|head| head.chars().next_back())
                .is_none_or(|ch| !is_word_code(ch));
            if boundary {
                let after_key = idx.saturating_add(key.len());
                let rest = window.get(after_key..).unwrap_or("");
                let (mut end, next_ch) = rest
                    .char_indices()
                    .find(|&(_, ch)| !is_word_code(ch))
                    .map_or((total, ' '), |(offset, ch)| {
                        (after_key.saturating_add(offset), ch)
                    });
                let identifier = next_ch == '_' || next_ch.is_ascii_digit();
                while end > after_key
                    && window.as_bytes().get(end.saturating_sub(1)) == Some(&b'\'')
                {
                    end = end.saturating_sub(1);
                }
                if !identifier {
                    let distance = usize_to_f64(total.saturating_sub(idx));
                    let mut weight = (-distance / params.cache_decay).exp();
                    if params.cache_context_boost > 0.0 && self.context.prev != ContextSlot::None {
                        let seen = context_before_bounded(
                            &window,
                            idx,
                            self.tail_truncated || self.cache_offset > 0,
                            self.cached_max_word_bytes,
                            &mut self.cache_prev_prev,
                            &mut self.cache_prev,
                        );
                        let same = seen.prev == self.context.prev
                            && (seen.prev != ContextSlot::Word || self.cache_prev == self.prev);
                        if same {
                            weight *= 1.0 + params.cache_context_boost;
                        }
                    }
                    mass += weight;
                    let word = window.get(idx..end).unwrap_or("");
                    if word.len() > key.len() {
                        if let Some(id) = model.vocab.find(word) {
                            let pos = self.candidate(model, ctx, id, None, None);
                            if let Some(cand) = self.cands.get_mut(pos) {
                                cand.cache += weight;
                            }
                        } else if let Some(cand) = self.cands.iter_mut().find(|cand| {
                            if cand.id != NONE {
                                return false;
                            }
                            let span_s = usize::try_from(cand.span.0).unwrap_or(0);
                            let span_e = usize::try_from(cand.span.1).unwrap_or(span_s);
                            window.get(span_s..span_e) == Some(word)
                        }) {
                            cand.cache += weight;
                        } else if let (Ok(span_s), Ok(span_e)) =
                            (u32::try_from(idx), u32::try_from(end))
                        {
                            self.cands.push(Candidate {
                                id: NONE,
                                span: (span_s, span_e),
                                cache: weight,
                                ..Candidate::default()
                            });
                        }
                    }
                }
            }
            if idx == 0 {
                break;
            }
            let next_limit = idx.saturating_add(key.len()).saturating_sub(1);
            limit = floor_char_boundary(&window, next_limit);
        }

        self.window = window;
        mass
    }
}

fn web_prob(model: &NgramModel, slot: u32, id: u32) -> f64 {
    let wid = usize::try_from(id)
        .ok()
        .and_then(|idx| model.web_id.get(idx))
        .copied()
        .unwrap_or(NONE);
    if wid == NONE {
        0.0
    } else {
        model.web.prob_of(slot, wid)
    }
}

fn interp(
    model: &NgramModel,
    ctx: &QueryContext<'_>,
    c1: f64,
    p0: f64,
    pw: f64,
    disc2: f64,
    disc3: f64,
) -> f64 {
    let params = &model.params;
    let p1 = params.mu1.mul_add(p0, c1) / (model.total + params.mu1);
    let q2 = if ctx.web_slot == NO_SLOT {
        p1
    } else {
        params.web_bigram.mul_add(pw, (1.0 - ctx.web_s) * p1)
    };
    let p2 = if ctx.cv > 0.0 {
        params.d2.mul_add(ctx.tv, params.mu2).mul_add(q2, disc2) / (ctx.cv + params.mu2)
    } else {
        q2
    };
    if ctx.cuv > 0.0 {
        params.d3.mul_add(ctx.tuv, params.mu3).mul_add(p2, disc3) / (ctx.cuv + params.mu3)
    } else {
        p2
    }
}

fn chain_score(model: &NgramModel, ctx: &QueryContext<'_>, cand: &Candidate) -> f64 {
    let params = &model.params;
    let c1 = usize::try_from(cand.id)
        .ok()
        .and_then(|idx| model.count.get(idx))
        .copied()
        .unwrap_or(0.0);
    interp(
        model,
        ctx,
        c1,
        model.p0(cand.id),
        cand.pw,
        (cand.c2 - params.d2).max(0.0),
        (cand.c3 - params.d3).max(0.0),
    )
}
