//! Instance-scoped [`NgramPredictor`] wrapper implementing [`WordPredictor`].

use std::{path::Path, sync::Arc};

use crate::{
    error::DevToolsError,
    predict::{
        PredictQuery, PredictSuggestion, WordPredictor, model::NgramModel, params::NgramParams,
        query::QueryState, snapshot, web::WebPrior,
    },
};

/// Snapshot filename written by [`NgramPredictor::persist_to_dir`].
pub const NGRAM_SNAPSHOT_FILENAME: &str = "ngram.snapshot";

/// Pure-Rust, instance-scoped personal word n-gram predictor (`CS-21`, `CS-22`).
pub struct NgramPredictor {
    engine_name: String,
    model: NgramModel,
    query: QueryState,
    show_threshold_override: Option<f64>,
}

impl std::fmt::Debug for NgramPredictor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NgramPredictor")
            .field("engine_name", &self.engine_name)
            .field("vocab_len", &self.model.vocab.len())
            .field("total_tokens", &self.model.total)
            .field("version", &self.model.version)
            .finish_non_exhaustive()
    }
}

impl NgramPredictor {
    /// Construct a fresh instance-scoped [`NgramPredictor`] validated fail-closed (`CS-37`).
    pub fn new(params: NgramParams, web_prior: Arc<WebPrior>) -> Result<Self, DevToolsError> {
        let model = NgramModel::try_new(params, web_prior)?;
        Ok(Self {
            engine_name: "ngram".to_owned(),
            model,
            query: QueryState::default(),
            show_threshold_override: None,
        })
    }

    /// Override the gating show threshold (evaluation may pass `f64::NEG_INFINITY`).
    pub const fn with_show_threshold(mut self, threshold: Option<f64>) -> Self {
        self.show_threshold_override = threshold;
        self
    }

    /// Borrow the active tuning parameters.
    pub const fn params(&self) -> &NgramParams {
        &self.model.params
    }

    /// Number of interned words in this predictor's vocabulary.
    pub fn vocab_len(&self) -> usize {
        self.model.vocab.len()
    }

    /// Number of learned vocabulary words beyond the shared web prior and `BOS`.
    pub fn learned_vocab_len(&self) -> usize {
        self.model.learned_vocab_len()
    }

    /// Total number of stored bigram follower entries.
    pub const fn bigram_count(&self) -> usize {
        self.model.bigram_count()
    }

    /// Total number of stored trigram entries.
    pub const fn trigram_count(&self) -> usize {
        self.model.trigram_count()
    }

    /// Estimated heap bytes held by the learned model alone (excluding query scratch and web prior).
    pub fn model_heap_bytes(&self) -> usize {
        self.model.heap_bytes()
    }

    /// Estimated heap bytes held by the learned model, query scratch, and attached web prior.
    pub fn heap_bytes(&self) -> usize {
        self.model
            .heap_bytes()
            .saturating_add(self.query.heap_bytes())
            .saturating_add(self.model.web.heap_bytes())
    }

    /// Learn from `prompt`, failing closed with [`DevToolsError::BudgetExceeded`] if prompt byte
    /// or word limits are exceeded before allocation (`CS-37`).
    pub fn try_observe(&mut self, prompt: &str) -> Result<(), DevToolsError> {
        self.model.try_learn(prompt)
    }

    /// Encode this predictor's learned state into a bounded, gzip-compressed, SHA-256-verified snapshot.
    pub fn encode_snapshot(&mut self) -> Result<Vec<u8>, DevToolsError> {
        self.model.prune_trigrams();
        snapshot::encode(&self.model)
    }

    /// Encode this predictor's learned state enforcing explicit uncompressed and compressed byte caps.
    pub fn encode_snapshot_with_limits(
        &mut self,
        max_decompressed_bytes: usize,
        max_compressed_bytes: usize,
    ) -> Result<Vec<u8>, DevToolsError> {
        self.model.prune_trigrams();
        snapshot::encode_with_limits(&self.model, max_decompressed_bytes, max_compressed_bytes)
    }

    /// Restore an [`NgramPredictor`] from snapshot bytes created by [`Self::encode_snapshot`].
    pub fn decode_snapshot(
        bytes: &[u8],
        params: NgramParams,
        web_prior: Arc<WebPrior>,
    ) -> Result<Self, DevToolsError> {
        params.validate()?;
        let model = snapshot::decode(bytes, params, web_prior)?;
        Ok(Self {
            engine_name: "ngram".to_owned(),
            model,
            query: QueryState::default(),
            show_threshold_override: None,
        })
    }

    /// Atomically persist `ngram.snapshot` inside `state_dir` with owner-only (`0o600`) permissions.
    pub fn persist_to_dir(&mut self, state_dir: &Path) -> Result<(), DevToolsError> {
        let bytes = self.encode_snapshot()?;
        snapshot::persist_atomic(state_dir, NGRAM_SNAPSHOT_FILENAME, &bytes)
    }

    /// Open from `state_dir/ngram.snapshot` via [`oms_platform_fs_safe::ConfinedRoot`], or
    /// return a fresh predictor when no snapshot exists yet.
    pub fn open_from_dir(
        state_dir: &Path,
        params: NgramParams,
        web_prior: Arc<WebPrior>,
    ) -> Result<Self, DevToolsError> {
        params.validate()?;
        match snapshot::load_confined(state_dir, NGRAM_SNAPSHOT_FILENAME)? {
            Some(bytes) => Self::decode_snapshot(&bytes, params, web_prior),
            None => Self::new(params, web_prior),
        }
    }
}

impl WordPredictor for NgramPredictor {
    fn engine_name(&self) -> &str {
        &self.engine_name
    }

    fn complete(&mut self, query: &PredictQuery<'_>) -> Option<PredictSuggestion> {
        let (suffix, confidence) = self
            .query
            .complete(&self.model, query.before, query.prefix)?;
        let gate = self
            .show_threshold_override
            .unwrap_or(self.model.params.show_threshold);
        (confidence >= gate).then_some(PredictSuggestion { suffix, confidence })
    }

    fn observe(&mut self, prompt: &str) {
        self.model.learn(prompt);
    }

    fn feedback(&mut self, _query: &PredictQuery<'_>, _suggestion: &str, _accepted: bool) {}
}
