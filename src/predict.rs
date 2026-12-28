//! Pure-Rust, instance-scoped word prediction, blending, and comparison harness.
//!
//! Ports the personal word n-gram engine, prose gating, confidence-weighted blending, and
//! non-mutating side-by-side engine comparator with zero Apple `AppKit` FFI (`CS-22`) and
//! zero process-global mutable statics (`CS-21`).

pub mod blend;
mod compaction;
pub mod compare;
pub mod hygiene;
pub mod limits;
pub mod model;
pub mod params;
pub mod predictor;
pub mod prose;
pub mod query;
pub mod snapshot;
mod snapshot_codec;
pub mod structures;
pub mod text;
pub mod vocab;
pub mod web;

pub use self::{
    blend::{DEFAULT_BLEND_SHOW_THRESHOLD, DEFAULT_NGRAM_BLEND_WEIGHT, ProseBlender},
    compare::{
        CompareLaneResult, CompareStepReport, PredictCompareHarness, ReplayEvaluationSummary,
    },
    limits::{
        DEFAULT_MODEL_BIGRAMS, DEFAULT_MODEL_HEAP_BYTES, DEFAULT_MODEL_PROMPT_BYTES,
        DEFAULT_MODEL_PROMPT_WORDS, DEFAULT_MODEL_TAIL_WORDS, DEFAULT_MODEL_TAILS_PER_WORD,
        DEFAULT_MODEL_TRIGRAM_PAIRS, DEFAULT_MODEL_TRIGRAMS, DEFAULT_MODEL_VOCAB_WORDS,
        DEFAULT_MODEL_WORD_BYTES, MAX_CACHE_WINDOW, MAX_MODEL_BIGRAMS, MAX_MODEL_HEAP_BYTES,
        MAX_MODEL_PROMPT_BYTES, MAX_MODEL_PROMPT_WORDS, MAX_MODEL_TAIL_WORDS,
        MAX_MODEL_TAILS_PER_WORD, MAX_MODEL_TRIGRAM_PAIRS, MAX_MODEL_TRIGRAMS,
        MAX_MODEL_VOCAB_WORDS, MAX_MODEL_WORD_BYTES, MAX_SESSION_PROMPTS, MIN_MODEL_HEAP_BYTES,
        NgramModelLimits,
    },
    params::NgramParams,
    predictor::{NGRAM_SNAPSHOT_FILENAME, NgramPredictor},
    prose::{
        ProseWord, is_js_space, is_learnable, is_letter, is_typed_like, is_word_char,
        mask_non_prose, prose_fraction, prose_words,
    },
    web::{
        MAX_WEB_PRIOR_BIGRAM_TEXT_BYTES, MAX_WEB_PRIOR_BIGRAMS, MAX_WEB_PRIOR_DICT_BYTES,
        MAX_WEB_PRIOR_DICT_WORDS, MAX_WEB_PRIOR_HEAP_BYTES, MAX_WEB_PRIOR_WORD_BYTES,
        MAX_WEB_PRIOR_WORD_TEXT_BYTES, MAX_WEB_PRIOR_WORDS, MIN_WEB_PRIOR_HEAP_BYTES,
        WebBigramEntry, WebPrior, WebPriorLimits, WebUnigramEntry,
    },
};

/// Editor state passed to a word-completion engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredictQuery<'text> {
    /// Prompt text before the word currently being typed.
    pub before: &'text str,
    /// Letters of the current word typed so far.
    pub prefix: &'text str,
}

/// Ghost-text suggestion returned by a [`WordPredictor`].
#[derive(Clone, Debug, PartialEq)]
pub struct PredictSuggestion {
    /// Non-empty characters appended after [`PredictQuery::prefix`].
    pub suffix: String,
    /// Calibrated confidence score in `[0.0, 1.0]`.
    pub confidence: f64,
}

/// Instance-scoped word-completion engine contract.
pub trait WordPredictor: Send {
    /// Stable human-readable identifier of this predictor engine.
    fn engine_name(&self) -> &str;

    /// Best completion for `query` gated by this engine's show threshold.
    ///
    /// Must not mutate learned vocabulary state (`&mut self` exists solely for query scratch).
    fn complete(&mut self, query: &PredictQuery<'_>) -> Option<PredictSuggestion>;

    /// Learn from one submitted prompt.
    fn observe(&mut self, prompt: &str);

    /// Record acceptance or rejection feedback for a previously shown suggestion.
    fn feedback(&mut self, query: &PredictQuery<'_>, suggestion: &str, accepted: bool);
}
