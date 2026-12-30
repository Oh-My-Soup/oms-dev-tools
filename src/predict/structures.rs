//! Data structures powering O(log n) prefix-constrained n-gram ranking.
//!
//! Uses safe bounds-checked access (`get`/`get_mut`) throughout so `#![forbid(unsafe_code)]`
//! and `clippy::indexing_slicing` hold with zero overrides.

use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
};

const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;
const EMPTY_KEY: u64 = u64::MAX;
const NO_LEAF: u32 = u32::MAX;

/// Deterministic multiply-rotate hasher for integer and string keys.
#[derive(Clone, Copy, Default)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const fn mix(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.mix(u64::from_le_bytes(*chunk));
        }
        if !rest.is_empty() {
            let mut padded = [0u8; 8];
            if let Some(target) = padded.get_mut(..rest.len()) {
                target.copy_from_slice(rest);
            }
            self.mix(u64::from_le_bytes(padded));
        }
    }

    fn finish(&self) -> u64 {
        self.hash
    }
}

/// `HashMap` backed by [`FxHasher`].
pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Compute a deterministic 64-bit hash of `text`.
pub fn hash_str(text: &str) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(text.as_bytes());
    hasher.mix(u64::try_from(text.len()).unwrap_or(u64::MAX));
    hasher.finish()
}

/// Open-addressing hash table mapping `u64` keys to compact `Copy` values.
#[derive(Clone)]
pub struct IdTable<V: Copy + Default> {
    keys: Vec<u64>,
    values: Vec<V>,
    shift: u32,
    len: usize,
}

impl<V: Copy + Default> IdTable<V> {
    /// Allocate a table sized for roughly `capacity` entries.
    pub fn with_capacity(capacity: usize) -> Self {
        let mut slots = 16usize;
        while slots.saturating_mul(3) < capacity.saturating_mul(4) {
            slots = slots.saturating_mul(2).max(16);
        }
        Self {
            keys: vec![EMPTY_KEY; slots],
            values: vec![V::default(); slots],
            shift: 64_u32.saturating_sub(slots.trailing_zeros()),
            len: 0,
        }
    }

    /// Number of stored keys.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Heap bytes occupied by the key and value buffers.
    pub const fn heap_bytes(&self) -> usize {
        self.keys
            .capacity()
            .saturating_mul(8)
            .saturating_add(self.values.capacity().saturating_mul(size_of::<V>()))
    }

    /// Additional heap bytes required if inserting one unseen key triggers table growth.
    pub const fn projected_insert_growth(&self) -> usize {
        if self.len.saturating_add(1).saturating_mul(4) > self.keys.len().saturating_mul(3) {
            self.keys
                .len()
                .saturating_mul(8usize.saturating_add(size_of::<V>()))
        } else {
            0
        }
    }

    fn slot(&self, key: u64) -> usize {
        let mask = self.keys.len().saturating_sub(1);
        let hashed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift;
        let mut pos = usize::try_from(hashed).unwrap_or(0) & mask;
        for _ in 0..self.keys.len() {
            let stored = self.keys.get(pos).copied().unwrap_or(EMPTY_KEY);
            if stored == key || stored == EMPTY_KEY {
                return pos;
            }
            pos = pos.saturating_add(1) & mask;
        }
        pos
    }

    /// Look up the value stored for `key`.
    pub fn get(&self, key: u64) -> Option<V> {
        let pos = self.slot(key);
        if self.keys.get(pos).copied() == Some(key) {
            self.values.get(pos).copied()
        } else {
            None
        }
    }

    /// Insert or update `key` with `updater`, returning `(new_value, inserted)`.
    pub fn update(&mut self, key: u64, updater: impl FnOnce(&mut V)) -> (V, bool) {
        if key == EMPTY_KEY {
            return (V::default(), false);
        }
        let mut pos = self.slot(key);
        let fresh = self.keys.get(pos).copied() != Some(key);
        if fresh {
            if self.len.saturating_add(1).saturating_mul(4) > self.keys.len().saturating_mul(3) {
                self.grow();
                pos = self.slot(key);
            }
            if let Some(slot_key) = self.keys.get_mut(pos) {
                *slot_key = key;
            }
            if let Some(slot_val) = self.values.get_mut(pos) {
                *slot_val = V::default();
            }
            self.len = self.len.saturating_add(1);
        }
        let result_val = if let Some(slot_val) = self.values.get_mut(pos) {
            updater(slot_val);
            *slot_val
        } else {
            V::default()
        };
        (result_val, fresh)
    }

    /// Iterate over all `(key, value)` pairs in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (u64, V)> + '_ {
        self.keys
            .iter()
            .zip(&self.values)
            .filter(|&(&key, _)| key != EMPTY_KEY)
            .map(|(&key, &value)| (key, value))
    }

    fn grow(&mut self) {
        let old_keys = std::mem::take(&mut self.keys);
        let old_values = std::mem::take(&mut self.values);
        let slots = old_keys.len().saturating_mul(2).max(16);
        self.keys = vec![EMPTY_KEY; slots];
        self.values = vec![V::default(); slots];
        self.shift = 64_u32.saturating_sub(slots.trailing_zeros());
        for (key, value) in old_keys.into_iter().zip(old_values) {
            if key != EMPTY_KEY {
                let pos = self.slot(key);
                if let Some(slot_key) = self.keys.get_mut(pos) {
                    *slot_key = key;
                }
                if let Some(slot_val) = self.values.get_mut(pos) {
                    *slot_val = value;
                }
            }
        }
    }
}

/// Binary indexed tree (Fenwick tree) supporting O(log n) point additions and prefix sums.
#[derive(Clone, Default)]
pub struct Fenwick {
    tree: Vec<f64>,
}

impl Fenwick {
    /// Build a Fenwick tree over `values` in O(n) time.
    pub fn new(values: impl ExactSizeIterator<Item = f64>) -> Self {
        let mut tree = Vec::with_capacity(values.len().saturating_add(1));
        tree.push(0.0);
        tree.extend(values);
        let count = tree.len().saturating_sub(1);
        for idx in 1..=count {
            let lsb = idx.isolate_lowest_one();
            let parent = idx.saturating_add(lsb);
            if parent <= count {
                let child_val = tree.get(idx).copied().unwrap_or(0.0);
                if let Some(parent_slot) = tree.get_mut(parent) {
                    *parent_slot += child_val;
                }
            }
        }
        Self { tree }
    }

    /// Add `delta` at zero-based index `idx`.
    pub fn add(&mut self, idx: usize, delta: f64) {
        let mut cursor = idx.saturating_add(1);
        while cursor < self.tree.len() {
            if let Some(slot) = self.tree.get_mut(cursor) {
                *slot += delta;
            }
            let lsb = cursor.isolate_lowest_one();
            if lsb == 0 {
                break;
            }
            cursor = cursor.saturating_add(lsb);
        }
    }

    /// Compute prefix sum over `[0, end)`.
    pub fn prefix(&self, end: usize) -> f64 {
        let mut sum = 0.0;
        let mut cursor = end.min(self.tree.len().saturating_sub(1));
        while cursor > 0 {
            sum += self.tree.get(cursor).copied().unwrap_or(0.0);
            let lsb = cursor.isolate_lowest_one();
            if lsb == 0 {
                break;
            }
            cursor = cursor.saturating_sub(lsb);
        }
        sum
    }

    /// Heap bytes occupied by the tree.
    pub const fn heap_bytes(&self) -> usize {
        self.tree.capacity().saturating_mul(8)
    }
}

/// Max segment tree over base word IDs supporting O(log n) updates and range top-k queries.
#[derive(Clone, Default)]
pub struct MaxTree {
    values: Vec<f64>,
    size: usize,
    best: Vec<u32>,
}

impl MaxTree {
    /// Build a max segment tree over `values` in O(n) time.
    pub fn new(values: Vec<f64>) -> Self {
        let size = values.len().next_power_of_two().max(1);
        let mut best = vec![NO_LEAF; size.saturating_mul(2)];
        for idx in 0..values.len() {
            if let (Some(slot), Ok(leaf_id)) =
                (best.get_mut(size.saturating_add(idx)), u32::try_from(idx))
            {
                *slot = leaf_id;
            }
        }
        let mut tree = Self { values, size, best };
        for node in (1..size).rev() {
            let left = tree
                .best
                .get(node.saturating_mul(2))
                .copied()
                .unwrap_or(NO_LEAF);
            let right = tree
                .best
                .get(node.saturating_mul(2).saturating_add(1))
                .copied()
                .unwrap_or(NO_LEAF);
            let winner = tree.pick(left, right);
            if let Some(slot) = tree.best.get_mut(node) {
                *slot = winner;
            }
        }
        tree
    }

    fn pick(&self, left: u32, right: u32) -> u32 {
        if left == NO_LEAF {
            return right;
        }
        if right == NO_LEAF {
            return left;
        }
        let left_val = usize::try_from(left)
            .ok()
            .and_then(|idx| self.values.get(idx))
            .copied()
            .unwrap_or(0.0);
        let right_val = usize::try_from(right)
            .ok()
            .and_then(|idx| self.values.get(idx))
            .copied()
            .unwrap_or(0.0);
        if right_val > left_val { right } else { left }
    }

    /// Update leaf `idx` to `value`.
    pub fn set(&mut self, idx: usize, value: f64) {
        let Some(slot) = self.values.get_mut(idx) else {
            return;
        };
        *slot = value;
        let mut node = self.size.saturating_add(idx) / 2;
        while node >= 1 {
            let left = self
                .best
                .get(node.saturating_mul(2))
                .copied()
                .unwrap_or(NO_LEAF);
            let right = self
                .best
                .get(node.saturating_mul(2).saturating_add(1))
                .copied()
                .unwrap_or(NO_LEAF);
            let winner = self.pick(left, right);
            if let Some(best_slot) = self.best.get_mut(node) {
                *best_slot = winner;
            }
            node >>= 1;
        }
    }

    fn key(&self, node: u32) -> f64 {
        let leaf = usize::try_from(node)
            .ok()
            .and_then(|idx| self.best.get(idx))
            .copied()
            .unwrap_or(NO_LEAF);
        if leaf == NO_LEAF {
            return f64::NEG_INFINITY;
        }
        usize::try_from(leaf)
            .ok()
            .and_then(|idx| self.values.get(idx))
            .copied()
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Append up to `limit` base IDs from `[lo, hi)` to `out` in descending score order.
    pub fn top_k(
        &self,
        lo: usize,
        hi: usize,
        limit: usize,
        heap: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) {
        if lo >= hi || limit == 0 {
            return;
        }
        heap.clear();
        let mut left = lo.saturating_add(self.size);
        let mut right = hi.saturating_add(self.size);
        while left < right {
            if left & 1 == 1 {
                if let Ok(node) = u32::try_from(left) {
                    self.push_heap(heap, node);
                }
                left = left.saturating_add(1);
            }
            if right & 1 == 1 {
                right = right.saturating_sub(1);
                if let Ok(node) = u32::try_from(right) {
                    self.push_heap(heap, node);
                }
            }
            left >>= 1;
            right >>= 1;
        }
        let mut emitted = 0usize;
        while emitted < limit {
            let Some(node) = self.pop_heap(heap) else {
                break;
            };
            let Ok(node_usize) = usize::try_from(node) else {
                break;
            };
            if node_usize >= self.size {
                if let Ok(leaf_id) = u32::try_from(node_usize.saturating_sub(self.size)) {
                    out.push(leaf_id);
                    emitted = emitted.saturating_add(1);
                }
            } else {
                self.push_heap(heap, node.saturating_mul(2));
                self.push_heap(heap, node.saturating_mul(2).saturating_add(1));
            }
        }
    }

    fn push_heap(&self, heap: &mut Vec<u32>, node: u32) {
        let Ok(node_idx) = usize::try_from(node) else {
            return;
        };
        if self.best.get(node_idx).copied().unwrap_or(NO_LEAF) == NO_LEAF {
            return;
        }
        let value = self.key(node);
        let mut idx = heap.len();
        heap.push(node);
        while idx > 0 {
            let parent = idx.saturating_sub(1) / 2;
            let parent_node = heap.get(parent).copied().unwrap_or(0);
            if self.key(parent_node) >= value {
                break;
            }
            if let Some(slot) = heap.get_mut(idx) {
                *slot = parent_node;
            }
            idx = parent;
        }
        if let Some(slot) = heap.get_mut(idx) {
            *slot = node;
        }
    }

    fn pop_heap(&self, heap: &mut Vec<u32>) -> Option<u32> {
        let top = *heap.first()?;
        let last = heap.pop()?;
        if heap.is_empty() {
            return Some(top);
        }
        let value = self.key(last);
        let mut idx = 0usize;
        loop {
            let mut child = idx.saturating_mul(2).saturating_add(1);
            if child >= heap.len() {
                break;
            }
            let right_child = child.saturating_add(1);
            if right_child < heap.len() {
                let left_node = heap.get(child).copied().unwrap_or(0);
                let right_node = heap.get(right_child).copied().unwrap_or(0);
                if self.key(right_node) > self.key(left_node) {
                    child = right_child;
                }
            }
            let child_node = heap.get(child).copied().unwrap_or(0);
            if self.key(child_node) <= value {
                break;
            }
            if let Some(slot) = heap.get_mut(idx) {
                *slot = child_node;
            }
            idx = child;
        }
        if let Some(slot) = heap.get_mut(idx) {
            *slot = last;
        }
        Some(top)
    }

    /// Heap bytes occupied by the tree.
    pub const fn heap_bytes(&self) -> usize {
        self.values
            .capacity()
            .saturating_mul(8)
            .saturating_add(self.best.capacity().saturating_mul(4))
    }
}

/// Sorted follower list of one bigram context word.
#[derive(Clone, Default)]
pub struct Followers {
    pub ids: Vec<u32>,
    pub counts: Vec<f64>,
    pub total: f64,
}

impl Followers {
    /// First index whose follower ID is `>= id`.
    pub fn lower_bound(&self, target_id: u32) -> usize {
        self.ids.partition_point(|&entry| entry < target_id)
    }

    /// Add `weight` to `target_id`; returns `true` when `target_id` is a new follower.
    pub fn add(&mut self, target_id: u32, weight: f64) -> bool {
        let pos = self.lower_bound(target_id);
        self.total += weight;
        if self.ids.get(pos).copied() == Some(target_id) {
            if let Some(slot) = self.counts.get_mut(pos) {
                *slot += weight;
            }
            false
        } else {
            self.ids.insert(pos, target_id);
            self.counts.insert(pos, weight);
            true
        }
    }

    /// Weighted count of `target_id` (`0.0` when absent).
    pub fn count(&self, target_id: u32) -> f64 {
        let pos = self.lower_bound(target_id);
        if self.ids.get(pos).copied() == Some(target_id) {
            self.counts.get(pos).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    }

    /// Number of distinct follower word types.
    pub fn types(&self) -> usize {
        self.ids.len()
    }

    /// Heap bytes occupied by the follower list.
    pub const fn heap_bytes(&self) -> usize {
        self.ids
            .capacity()
            .saturating_mul(4)
            .saturating_add(self.counts.capacity().saturating_mul(8))
    }

    /// Additional heap bytes required to insert one new follower entry.
    pub fn projected_add_growth(&self) -> usize {
        if self.ids.len() == self.ids.capacity() {
            self.ids.capacity().max(4).saturating_mul(12)
        } else {
            0
        }
    }
}
