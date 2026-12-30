//! Vocabulary compaction, range-tree rebuilding, heap estimation, and trigram pruning for [`NgramModel`].

use crate::predict::{
    limits::{estimate_range_tree_heap_bytes, vec_push_growth_bytes},
    model::{NONE, NgramModel},
    structures::{Fenwick, Followers, IdTable, MaxTree},
};

impl NgramModel {
    /// Estimated heap bytes held by the learned model (excluding shared [`crate::predict::WebPrior`]).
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
            .saturating_add(self.session.heap_bytes())
    }

    pub(crate) fn projected_compaction_heap(&self) -> usize {
        let current_trees = self
            .fenwick
            .heap_bytes()
            .saturating_add(self.max_tree.heap_bytes());
        let next_trees = estimate_range_tree_heap_bytes(self.vocab.len());
        self.heap_bytes()
            .saturating_add(next_trees.saturating_sub(current_trees))
    }

    pub(crate) fn projected_intern_delta(&self, word_len: usize) -> usize {
        let per_id_growth = vec_push_growth_bytes(self.count.len(), self.count.capacity(), 8)
            .saturating_add(vec_push_growth_bytes(
                self.raw.len(),
                self.raw.capacity(),
                4,
            ))
            .saturating_add(vec_push_growth_bytes(
                self.web_id.len(),
                self.web_id.capacity(),
                4,
            ))
            .saturating_add(vec_push_growth_bytes(
                self.flags.len(),
                self.flags.capacity(),
                1,
            ))
            .saturating_add(vec_push_growth_bytes(
                self.ctx_slot.len(),
                self.ctx_slot.capacity(),
                4,
            ));
        let current_trees = self
            .fenwick
            .heap_bytes()
            .saturating_add(self.max_tree.heap_bytes());
        let future_trees = estimate_range_tree_heap_bytes(self.vocab.len().saturating_add(1));
        self.vocab
            .projected_intern_growth(word_len)
            .saturating_add(per_id_growth)
            .saturating_add(future_trees.saturating_sub(current_trees))
    }

    pub(crate) fn fits_heap_budget(&self, delta_bytes: usize) -> bool {
        self.heap_bytes().saturating_add(delta_bytes) <= self.params.limits.max_heap_bytes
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

        let mut pairs = IdTable::with_capacity(self.pairs.len().max(16));
        for (key, pair_idx) in self.pairs.iter() {
            let old_u = usize::try_from(key >> 32).unwrap_or(0);
            let old_v = usize::try_from(key & 0xffff_ffff).unwrap_or(0);
            if let (Some(&new_u), Some(&new_v)) = (remap.get(old_u), remap.get(old_v)) {
                let new_key = (u64::from(new_u) << 32) | u64::from(new_v);
                pairs.update(new_key, |slot| *slot = pair_idx);
            }
        }
        self.pairs = pairs;

        let mut tri = IdTable::with_capacity(self.tri.len().max(16));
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
        let mut tri = IdTable::with_capacity(kept.max(16));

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
        let mut pairs = IdTable::with_capacity(self.pair_total.len().max(16));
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
