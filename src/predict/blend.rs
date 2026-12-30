//! Confidence-weighted blending of n-gram and secondary word predictions.

use crate::{
    error::DevToolsError,
    predict::{PredictQuery, PredictSuggestion, WordPredictor},
};

/// Default share of the blend attributed to the n-gram predictor (`0.30`).
pub const DEFAULT_NGRAM_BLEND_WEIGHT: f64 = 0.30;

/// Default minimum blended confidence required to show ghost text (`0.05`).
pub const DEFAULT_BLEND_SHOW_THRESHOLD: f64 = 0.05;

/// Confidence-weighted blender combining an n-gram prediction with an optional secondary predictor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProseBlender {
    ngram_weight: f64,
    show_threshold: f64,
}

impl Default for ProseBlender {
    fn default() -> Self {
        Self {
            ngram_weight: DEFAULT_NGRAM_BLEND_WEIGHT,
            show_threshold: DEFAULT_BLEND_SHOW_THRESHOLD,
        }
    }
}

impl ProseBlender {
    /// Construct a validated [`ProseBlender`].
    pub fn new(ngram_weight: f64, show_threshold: f64) -> Result<Self, DevToolsError> {
        if !ngram_weight.is_finite() || !(0.0..=1.0).contains(&ngram_weight) {
            return Err(DevToolsError::InvalidConfig {
                field: "ngram_weight",
                reason: "must be finite and in 0.0..=1.0".to_owned(),
            });
        }
        if !show_threshold.is_finite() || !(0.0..=1.0).contains(&show_threshold) {
            return Err(DevToolsError::InvalidConfig {
                field: "show_threshold",
                reason: "must be finite and in 0.0..=1.0".to_owned(),
            });
        }
        Ok(Self {
            ngram_weight,
            show_threshold,
        })
    }

    /// Configured n-gram blend weight.
    pub const fn ngram_weight(&self) -> f64 {
        self.ngram_weight
    }

    /// Configured minimum blended confidence threshold.
    pub const fn show_threshold(&self) -> f64 {
        self.show_threshold
    }

    /// Blend one n-gram suggestion and one secondary suggestion into a single gated suggestion.
    ///
    /// When both engines pick the same case-insensitive suffix, their weighted confidences sum;
    /// otherwise the higher weighted score wins. Degrades gracefully when either input is `None`.
    pub fn blend(
        &self,
        ngram: Option<&PredictSuggestion>,
        secondary: Option<&PredictSuggestion>,
    ) -> Option<PredictSuggestion> {
        let secondary_weight = 1.0 - self.ngram_weight;
        let agree = match (ngram, secondary) {
            (Some(left), Some(right)) => left.suffix.to_lowercase() == right.suffix.to_lowercase(),
            _ => false,
        };
        let shared = match (ngram, secondary) {
            (Some(left), Some(right)) if agree => self
                .ngram_weight
                .mul_add(left.confidence, secondary_weight * right.confidence),
            _ => 0.0,
        };
        let ngram_score = if agree {
            shared
        } else {
            ngram.map_or(0.0, |item| self.ngram_weight * item.confidence)
        };
        let secondary_score = if agree {
            shared
        } else {
            secondary.map_or(0.0, |item| secondary_weight * item.confidence)
        };
        let winner = if ngram_score >= secondary_score {
            ngram
        } else {
            secondary
        };
        let confidence = ngram_score.max(secondary_score);
        winner
            .filter(|_| confidence >= self.show_threshold)
            .map(|pick| PredictSuggestion {
                suffix: pick.suffix.clone(),
                confidence,
            })
    }

    /// Query `primary` and an optional `secondary` predictor and return their blended suggestion.
    pub fn complete_with(
        &self,
        primary: &mut dyn WordPredictor,
        secondary: Option<&mut dyn WordPredictor>,
        query: &PredictQuery<'_>,
    ) -> Option<PredictSuggestion> {
        let ngram_pick = primary.complete(query);
        let secondary_pick = secondary.and_then(|engine| engine.complete(query));
        self.blend(ngram_pick.as_ref(), secondary_pick.as_ref())
    }
}
