//! Validated resource limits (`CS-37`) for [`crate::predict::model::NgramModel`] and snapshots.

use serde::{Deserialize, Serialize};

use crate::{error::DevToolsError, num::usize_to_u64_sat};

/// Hard upper bound on `NgramParams::cache_window` (`CS-37`).
pub const MAX_CACHE_WINDOW: usize = 65_536;

/// Hard upper bound on `NgramParams::session_prompts` (`CS-37`).
pub const MAX_SESSION_PROMPTS: usize = 256;

/// Default maximum learned (non-web-prior) vocabulary words per model.
pub const DEFAULT_MODEL_VOCAB_WORDS: usize = 50_000;

/// Hard upper bound on learned vocabulary words per model (`CS-37`).
pub const MAX_MODEL_VOCAB_WORDS: usize = 100_000;

/// Default maximum UTF-8 byte length of any single learned word.
pub const DEFAULT_MODEL_WORD_BYTES: usize = 128;

/// Hard upper bound on UTF-8 byte length of any single learned word (`CS-37`).
pub const MAX_MODEL_WORD_BYTES: usize = 256;

/// Default maximum total bigram follower entries across all contexts.
pub const DEFAULT_MODEL_BIGRAMS: usize = 100_000;

/// Hard upper bound on total bigram follower entries (`CS-37`).
pub const MAX_MODEL_BIGRAMS: usize = 250_000;

/// Default maximum distinct trigram context pairs `(u, v)`.
pub const DEFAULT_MODEL_TRIGRAM_PAIRS: usize = 50_000;

/// Hard upper bound on distinct trigram context pairs (`CS-37`).
pub const MAX_MODEL_TRIGRAM_PAIRS: usize = 150_000;

/// Default maximum total trigram entries `(u, v, w)`.
pub const DEFAULT_MODEL_TRIGRAMS: usize = 100_000;

/// Hard upper bound on total trigram entries (`CS-37`).
pub const MAX_MODEL_TRIGRAMS: usize = 250_000;

/// Default maximum distinct words tracked in the case-tail map.
pub const DEFAULT_MODEL_TAIL_WORDS: usize = 25_000;

/// Hard upper bound on distinct words tracked in the case-tail map (`CS-37`).
pub const MAX_MODEL_TAIL_WORDS: usize = 50_000;

/// Default maximum distinct non-plain case forms stored per word.
pub const DEFAULT_MODEL_TAILS_PER_WORD: usize = 8;

/// Hard upper bound on distinct case forms stored per word (`CS-37`).
pub const MAX_MODEL_TAILS_PER_WORD: usize = 16;

/// Default maximum raw UTF-8 prompt bytes accepted by `learn` / `observe`.
pub const DEFAULT_MODEL_PROMPT_BYTES: usize = 64 * 1024;

/// Hard upper bound on raw UTF-8 prompt bytes accepted per prompt (`CS-37`).
pub const MAX_MODEL_PROMPT_BYTES: usize = 256 * 1024;

/// Default maximum prose words processed per prompt and retained per session prompt entry.
pub const DEFAULT_MODEL_PROMPT_WORDS: usize = 2_048;

/// Hard upper bound on prose words processed per prompt (`CS-37`).
pub const MAX_MODEL_PROMPT_WORDS: usize = 8_192;

/// Default maximum estimated learned-model heap bytes (excluding shared `WebPrior`, 32 MiB).
pub const DEFAULT_MODEL_HEAP_BYTES: usize = 32 * 1024 * 1024;

/// Hard upper bound on estimated learned-model heap bytes (64 MiB, `CS-37`).
pub const MAX_MODEL_HEAP_BYTES: usize = 64 * 1024 * 1024;

/// Minimum configurable model heap budget (4 KiB).
pub const MIN_MODEL_HEAP_BYTES: usize = 4_096;

/// Resource caps enforced before allocation in [`crate::predict::model::NgramModel`] and
/// [`crate::predict::snapshot`] (`CS-37`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NgramModelLimits {
    pub max_vocab_words: usize,
    pub max_word_bytes: usize,
    pub max_bigrams: usize,
    pub max_trigram_pairs: usize,
    pub max_trigrams: usize,
    pub max_tail_words: usize,
    pub max_tails_per_word: usize,
    pub max_prompt_bytes: usize,
    pub max_prompt_words: usize,
    pub max_heap_bytes: usize,
}

impl Default for NgramModelLimits {
    fn default() -> Self {
        Self {
            max_vocab_words: DEFAULT_MODEL_VOCAB_WORDS,
            max_word_bytes: DEFAULT_MODEL_WORD_BYTES,
            max_bigrams: DEFAULT_MODEL_BIGRAMS,
            max_trigram_pairs: DEFAULT_MODEL_TRIGRAM_PAIRS,
            max_trigrams: DEFAULT_MODEL_TRIGRAMS,
            max_tail_words: DEFAULT_MODEL_TAIL_WORDS,
            max_tails_per_word: DEFAULT_MODEL_TAILS_PER_WORD,
            max_prompt_bytes: DEFAULT_MODEL_PROMPT_BYTES,
            max_prompt_words: DEFAULT_MODEL_PROMPT_WORDS,
            max_heap_bytes: DEFAULT_MODEL_HEAP_BYTES,
        }
    }
}

impl NgramModelLimits {
    /// Validate every limit fail-closed against hard `CS-37` maxima.
    pub fn validate(&self) -> Result<(), DevToolsError> {
        check_range(
            "limits.max_vocab_words",
            self.max_vocab_words,
            1,
            MAX_MODEL_VOCAB_WORDS,
        )?;
        check_range(
            "limits.max_word_bytes",
            self.max_word_bytes,
            4,
            MAX_MODEL_WORD_BYTES,
        )?;
        check_range("limits.max_bigrams", self.max_bigrams, 1, MAX_MODEL_BIGRAMS)?;
        check_range(
            "limits.max_trigram_pairs",
            self.max_trigram_pairs,
            1,
            MAX_MODEL_TRIGRAM_PAIRS,
        )?;
        check_range(
            "limits.max_trigrams",
            self.max_trigrams,
            1,
            MAX_MODEL_TRIGRAMS,
        )?;
        check_range(
            "limits.max_tail_words",
            self.max_tail_words,
            1,
            MAX_MODEL_TAIL_WORDS,
        )?;
        check_range(
            "limits.max_tails_per_word",
            self.max_tails_per_word,
            1,
            MAX_MODEL_TAILS_PER_WORD,
        )?;
        check_range(
            "limits.max_prompt_bytes",
            self.max_prompt_bytes,
            64,
            MAX_MODEL_PROMPT_BYTES,
        )?;
        check_range(
            "limits.max_prompt_words",
            self.max_prompt_words,
            1,
            MAX_MODEL_PROMPT_WORDS,
        )?;
        check_range(
            "limits.max_heap_bytes",
            self.max_heap_bytes,
            MIN_MODEL_HEAP_BYTES,
            MAX_MODEL_HEAP_BYTES,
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

/// Estimate the initial heap allocation of an [`crate::predict::model::NgramModel`] before
/// constructing its backing arrays, `Fenwick`, and `MaxTree`.
pub(crate) fn estimate_initial_model_heap_bytes(
    vocab_len: usize,
    text_bytes: usize,
    web_len: usize,
) -> usize {
    let vocab_index_slots = vocab_len
        .saturating_mul(4)
        .div_ceil(3)
        .saturating_add(1)
        .next_power_of_two()
        .max(16);
    let vocab_bytes = text_bytes
        .saturating_add(vocab_len.saturating_mul(4))
        .saturating_add(vocab_index_slots.saturating_mul(4));
    let per_id_bytes = vocab_len
        .saturating_mul(21)
        .saturating_add(web_len.saturating_mul(4));
    let tree_bytes = estimate_range_tree_heap_bytes(vocab_len);
    // Initial empty `pairs` and `tri` tables (`with_capacity(16)` -> 32 slots each).
    let initial_tables = 32usize
        .saturating_mul(12)
        .saturating_add(32usize.saturating_mul(16));
    vocab_bytes
        .saturating_add(per_id_bytes)
        .saturating_add(tree_bytes)
        .saturating_add(initial_tables)
}

/// Exact heap bytes occupied by `Fenwick` + `MaxTree` for `base_len` sorted base words.
pub(crate) fn estimate_range_tree_heap_bytes(base_len: usize) -> usize {
    let fenwick_bytes = base_len.saturating_add(1).saturating_mul(8);
    let max_tree_size = base_len.next_power_of_two().max(1);
    let max_tree_bytes = base_len
        .saturating_mul(8)
        .saturating_add(max_tree_size.saturating_mul(8));
    fenwick_bytes.saturating_add(max_tree_bytes)
}

/// Helper converting an exceeded count/byte check into [`DevToolsError::BudgetExceeded`].
pub(crate) fn budget_exceeded(
    resource: &'static str,
    observed: usize,
    max: usize,
) -> DevToolsError {
    DevToolsError::BudgetExceeded {
        resource,
        observed: usize_to_u64_sat(observed),
        max: usize_to_u64_sat(max),
    }
}

/// Worst-case byte growth when pushing one element of `elem_bytes` to a `Vec` with `(len, cap)`.
pub(crate) fn vec_push_growth_bytes(len: usize, cap: usize, elem_bytes: usize) -> usize {
    if len == cap {
        cap.max(4).saturating_mul(elem_bytes)
    } else {
        0
    }
}
