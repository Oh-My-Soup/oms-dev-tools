//! Side-by-side non-mutating predictor comparison and offline replay harness (`oms predict`).

use std::sync::Arc;

use oms_sdk::{Clock, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    error::DevToolsError,
    num::{usize_to_f64, usize_to_u64_sat},
    predict::{
        PredictQuery, PredictSuggestion, WordPredictor,
        limits::MAX_CACHE_WINDOW,
        prose::prose_words,
        query::{leading_window, trailing_window},
    },
};

/// Maximum engine lanes permitted in a single [`PredictCompareHarness`] (`CS-37`).
pub const MAX_COMPARE_LANES: usize = 16;

/// One engine lane's response to a single comparison query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareLaneResult {
    pub engine_name: String,
    pub suffix: Option<String>,
    pub confidence: Option<f64>,
    pub elapsed_ms: u64,
}

/// Side-by-side results across all registered lanes for a single query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareStepReport {
    pub before: String,
    pub prefix: String,
    pub lanes: Vec<CompareLaneResult>,
}

/// Offline keystroke-savings replay metrics for one predictor lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayEvaluationSummary {
    pub engine_name: String,
    pub total_words: usize,
    pub total_characters: usize,
    pub accepted_words: usize,
    pub keystrokes_saved: usize,
    pub keystroke_savings_rate: f64,
    pub wrong_ghost_words: usize,
    pub wrong_ghosts_per_100_words: f64,
}

/// Side-by-side word-prediction comparison harness.
///
/// Comparison queries NEVER call `observe` or `feedback`, guaranteeing interactive
/// evaluation typing does not mutate engine state.
pub struct PredictCompareHarness {
    lanes: Vec<Box<dyn WordPredictor>>,
    clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for PredictCompareHarness {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.lanes.iter().map(|lane| lane.engine_name()).collect();
        formatter
            .debug_struct("PredictCompareHarness")
            .field("lanes", &names)
            .finish_non_exhaustive()
    }
}

impl Default for PredictCompareHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl PredictCompareHarness {
    /// Construct an empty harness using [`SystemClock`].
    pub fn new() -> Self {
        Self {
            lanes: Vec::new(),
            clock: Arc::new(SystemClock),
        }
    }

    /// Construct an empty harness with an injected [`Clock`] (`CS-51`, `CS-52`).
    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        Self {
            lanes: Vec::new(),
            clock,
        }
    }

    /// Register a predictor lane, bounded by [`MAX_COMPARE_LANES`].
    pub fn add_lane(&mut self, predictor: Box<dyn WordPredictor>) -> Result<(), DevToolsError> {
        let next_len = self.lanes.len().saturating_add(1);
        if next_len > MAX_COMPARE_LANES {
            return Err(DevToolsError::BudgetExceeded {
                resource: "predict_compare_lanes",
                observed: usize_to_u64_sat(next_len),
                max: usize_to_u64_sat(MAX_COMPARE_LANES),
            });
        }
        self.lanes.push(predictor);
        Ok(())
    }

    /// Number of registered comparison lanes.
    pub fn lane_count(&self) -> usize {
        self.lanes.len()
    }

    /// Query every lane side by side without teaching or sending feedback to any lane.
    ///
    /// Windows `query.before` to at most [`MAX_CACHE_WINDOW`] trailing bytes before passing
    /// it to lanes or copying into [`CompareStepReport`].
    pub fn compare(&mut self, query: &PredictQuery<'_>) -> CompareStepReport {
        let before_window = trailing_window(query.before, MAX_CACHE_WINDOW);
        let prefix_window = leading_window(query.prefix, MAX_CACHE_WINDOW);
        let bounded_query = PredictQuery {
            before: before_window,
            prefix: query.prefix,
        };
        let mut results = Vec::with_capacity(self.lanes.len());
        for lane in &mut self.lanes {
            let started = self.clock.now_unix_ms();
            let suggestion = lane.complete(&bounded_query);
            let elapsed_ms = self.clock.now_unix_ms().saturating_sub(started);
            let (suffix, confidence) = match suggestion {
                Some(PredictSuggestion { suffix, confidence }) => (Some(suffix), Some(confidence)),
                None => (None, None),
            };
            results.push(CompareLaneResult {
                engine_name: lane.engine_name().to_owned(),
                suffix,
                confidence,
                elapsed_ms,
            });
        }
        CompareStepReport {
            before: before_window.to_owned(),
            prefix: prefix_window.to_owned(),
            lanes: results,
        }
    }

    /// Evaluate every registered lane offline over a held-out prompt corpus without
    /// modifying any lane's learned vocabulary.
    ///
    /// For each prose word of length >= `min_prefix_chars + 1`, steps character by character
    /// from `min_prefix_chars` until either the engine predicts the exact remaining suffix
    /// (counted as accepted via Tab) or the word finishes.
    pub fn evaluate_offline(
        &mut self,
        prompts: &[&str],
        min_prefix_chars: usize,
    ) -> Result<Vec<ReplayEvaluationSummary>, DevToolsError> {
        if min_prefix_chars == 0 {
            return Err(DevToolsError::InvalidConfig {
                field: "min_prefix_chars",
                reason: "must be at least 1".to_owned(),
            });
        }
        let mut summaries = Vec::with_capacity(self.lanes.len());
        for lane in &mut self.lanes {
            let mut total_words = 0usize;
            let mut total_characters = 0usize;
            let mut accepted_words = 0usize;
            let mut keystrokes_saved = 0usize;
            let mut wrong_ghost_words = 0usize;

            for prompt in prompts {
                for span in prose_words(prompt) {
                    let Some(word) = prompt.get(span.start..span.end) else {
                        continue;
                    };
                    let before = prompt.get(..span.start).unwrap_or("");
                    let char_indices: Vec<(usize, char)> = word.char_indices().collect();
                    let char_len = char_indices.len();
                    total_words = total_words.saturating_add(1);
                    total_characters = total_characters.saturating_add(char_len);
                    if char_len <= min_prefix_chars {
                        continue;
                    }
                    let mut saw_wrong = false;
                    for step in min_prefix_chars..char_len {
                        let Some(&(split_byte, _)) = char_indices.get(step) else {
                            break;
                        };
                        let prefix = word.get(..split_byte).unwrap_or("");
                        let expected_suffix = word.get(split_byte..).unwrap_or("");
                        if let Some(suggestion) = lane.complete(&PredictQuery { before, prefix }) {
                            if suggestion.suffix == expected_suffix {
                                accepted_words = accepted_words.saturating_add(1);
                                // Accepting saves the remaining letters minus 1 Tab keystroke.
                                let saved = char_len.saturating_sub(step).saturating_sub(1);
                                keystrokes_saved = keystrokes_saved.saturating_add(saved);
                                break;
                            }
                            saw_wrong = true;
                        }
                    }
                    if saw_wrong {
                        wrong_ghost_words = wrong_ghost_words.saturating_add(1);
                    }
                }
            }

            let keystroke_savings_rate = if total_characters == 0 {
                0.0
            } else {
                usize_to_f64(keystrokes_saved) / usize_to_f64(total_characters)
            };
            let wrong_ghosts_per_100_words = if total_words == 0 {
                0.0
            } else {
                (usize_to_f64(wrong_ghost_words) * 100.0) / usize_to_f64(total_words)
            };

            summaries.push(ReplayEvaluationSummary {
                engine_name: lane.engine_name().to_owned(),
                total_words,
                total_characters,
                accepted_words,
                keystrokes_saved,
                keystroke_savings_rate,
                wrong_ghost_words,
                wrong_ghosts_per_100_words,
            });
        }
        Ok(summaries)
    }
}
