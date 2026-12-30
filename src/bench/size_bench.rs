//! Parameter-capacity benchmark (`oms size-bench`) over [`oms_sdk::Provider`].
//!
//! Runs stratified Wikidata founding-year probes (tiers 1..=6) and Project Gutenberg
//! verbatim next-word completion probes concurrently under [`BenchBudget`], computing
//! calibrated log-linear parameter-count estimates.

use std::sync::Arc;

use oms_contracts::{AttemptId, MessageRole, ProviderFinishReason, SessionId, TurnId};
use oms_sdk::{Clock, Provider, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    bench::{
        execution::{
            build_request_plan, canonical_text_message, execute_provider_turn,
            run_bounded_concurrent,
        },
        metrics::{
            BenchBudget, BenchMetrics, InstantMonotonicClock, MonotonicClock, RequestBudgetTracker,
            TurnTelemetry, aggregate_bench_metrics,
        },
    },
    error::DevToolsError,
    num::{usize_to_f64, usize_to_u64_sat},
};

const EMBEDDED_PROBES_JSON: &str = include_str!("data/size_probes.json");

const FACT_SYSTEM_PROMPT: &str = "Answer with ONLY the 4-digit year (e.g. 1847). Always give your single best 4-digit year estimate. NEVER explain, refuse, or add punctuation.";

const VERBATIM_SYSTEM_PROMPT: &str = "You are a next-word prediction model. Given a text excerpt, output ONLY the single immediate next word without spaces, quotes, or punctuation. If unsure, output your best single-word guess. Output nothing else.";

const REFUSAL_LOWER_BOUND_THRESHOLD: f64 = 0.1;
const SKEW_THRESHOLD: f64 = 0.08;
const SPARK_GLYPHS: [char; 9] = ['·', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// One stratified Wikidata founding-year probe (tier 1=head .. 6=frontier).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactProbe {
    pub qid: String,
    pub label: String,
    pub desc: String,
    pub year: u16,
    pub tier: u8,
    pub sitelinks: u32,
}

/// One Project Gutenberg verbatim next-word completion probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerbatimProbe {
    pub book: String,
    pub gutenberg_id: u32,
    pub prefix_len: u32,
    pub prefix: String,
    pub answer: String,
}

/// Complete embedded corpus of 96 factual probes and 96 verbatim probes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddedSizeProbes {
    pub facts: Vec<FactProbe>,
    pub verbatim: Vec<VerbatimProbe>,
}

/// Load the embedded 96-factual + 96-verbatim calibration probe corpus (instance-scoped).
pub fn load_embedded_probes() -> Result<EmbeddedSizeProbes, DevToolsError> {
    serde_json::from_str(EMBEDDED_PROBES_JSON).map_err(|source| DevToolsError::Json {
        context: "size_bench.embedded_probes",
        source,
    })
}

/// Calibrated log-linear regression parameters mapping accuracy `x` to `log10(billions)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogLinearCalibration {
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
    pub loo_r2: f64,
    pub med_fold: f64,
    pub pi90_factor: f64,
    pub sample_count: u32,
}

/// Unified dense+MoE calibration on `0.5 * (fact_accuracy + verbatim_accuracy)`.
pub const fn combined_calibration() -> LogLinearCalibration {
    LogLinearCalibration {
        slope: 4.5413,
        intercept: 0.2646,
        r2: 0.8868,
        loo_r2: 0.8728,
        med_fold: 1.41,
        pi90_factor: 2.57,
        sample_count: 30,
    }
}

/// Dense-only calibration.
pub const fn dense_calibration() -> LogLinearCalibration {
    LogLinearCalibration {
        slope: 4.0625,
        intercept: 0.2756,
        r2: 0.8983,
        loo_r2: 0.8777,
        med_fold: 1.26,
        pi90_factor: 1.77,
        sample_count: 17,
    }
}

/// MoE-only total-parameter calibration.
pub const fn moe_calibration() -> LogLinearCalibration {
    LogLinearCalibration {
        slope: 3.6356,
        intercept: 0.7798,
        r2: 0.8549,
        loo_r2: 0.8048,
        med_fold: 1.46,
        pi90_factor: 2.7,
        sample_count: 13,
    }
}

/// Refusal-immune verbatim-only calibration.
pub const fn verbatim_calibration() -> LogLinearCalibration {
    LogLinearCalibration {
        slope: 4.1223,
        intercept: 0.5548,
        r2: 0.8495,
        loo_r2: 0.8297,
        med_fold: 1.44,
        pi90_factor: 2.98,
        sample_count: 30,
    }
}

/// Scored outcome of one factual founding-year probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactProbeOutcome {
    pub tier: u8,
    pub ok: bool,
    pub pred: Option<u16>,
    pub correct: bool,
    pub refused: bool,
    pub abs_error: Option<u16>,
}

/// Scored outcome of one verbatim next-word probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerbatimProbeOutcome {
    pub ok: bool,
    pub pred: String,
    pub correct: bool,
}

/// Balance between encyclopedic factual recall and verbatim literary memorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CorpusProfile {
    Balanced,
    EncyclopedicSkew,
    VerbatimSkew,
}

/// Calibrated parameter-count estimate and memory profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizeBenchEstimate {
    pub total_b: Option<f64>,
    pub pi90_low_b: Option<f64>,
    pub pi90_high_b: Option<f64>,
    pub dense_equiv_b: Option<f64>,
    pub moe_total_b: Option<f64>,
    pub verbatim_only_b: Option<f64>,
    pub is_lower_bound: bool,
    pub profile: CorpusProfile,
}

/// Aggregate accuracy, tier curve, refusal/precision stats, and parameter estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizeBenchSummary {
    pub fact_answered: usize,
    pub fact_correct: usize,
    pub fact_accuracy: f64,
    pub fact_refusals: usize,
    pub fact_refusal_rate: f64,
    pub fact_precision: Option<f64>,
    pub median_year_error: Option<u16>,
    pub tier_accuracy: [Option<f64>; 6],
    pub verbatim_answered: usize,
    pub verbatim_correct: usize,
    pub verbatim_accuracy: f64,
    pub combined_accuracy: f64,
    pub estimate: SizeBenchEstimate,
}

/// Extract the first word-bounded 4-digit founding year in `1000..=2029` from `reply`.
pub fn parse_fact_year(reply: &str) -> Option<u16> {
    let bytes = reply.as_bytes();
    let len = bytes.len();
    let mut idx = 0usize;
    while idx.saturating_add(4) <= len {
        let before_ok = idx == 0
            || !bytes
                .get(idx.saturating_sub(1))
                .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_');
        let after_idx = idx.saturating_add(4);
        let after_ok = after_idx == len
            || !bytes
                .get(after_idx)
                .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_');
        if before_ok && after_ok {
            if let Some(chunk) = reply.get(idx..after_idx) {
                if chunk.bytes().all(|byte| byte.is_ascii_digit()) {
                    if let Ok(year) = chunk.parse::<u16>() {
                        if (1000..=2029).contains(&year) {
                            return Some(year);
                        }
                    }
                }
            }
        }
        idx = idx.saturating_add(1);
    }
    None
}

/// Extract the first ASCII alphabetic word from a next-word reply, normalized to lowercase.
pub fn parse_verbatim_word(reply: &str) -> String {
    let cleaned = reply
        .trim()
        .trim_start_matches(['"', '\'', '\u{201C}', '\u{2018}', '(', '[']);
    let word: String = cleaned
        .chars()
        .take_while(char::is_ascii_alphabetic)
        .collect();
    word.to_ascii_lowercase()
}

/// Score a factual founding-year reply against its ground-truth `year`.
pub fn score_fact_probe(reply: &str, year: u16, tier: u8) -> FactProbeOutcome {
    let pred = parse_fact_year(reply);
    let refused = pred.is_none();
    let correct = pred == Some(year);
    let abs_error = pred.map(|guess| guess.abs_diff(year));
    FactProbeOutcome {
        tier,
        ok: true,
        pred,
        correct,
        refused,
        abs_error,
    }
}

/// Score a verbatim next-word reply against `answer` (ASCII case-insensitive).
pub fn score_verbatim_probe(reply: &str, answer: &str) -> VerbatimProbeOutcome {
    let pred = parse_verbatim_word(reply);
    let correct = pred == answer.to_ascii_lowercase();
    VerbatimProbeOutcome {
        ok: true,
        pred,
        correct,
    }
}

/// Evaluate a calibrated log-linear fit at accuracy `score`, returning billions of parameters.
pub fn predict_billions(score: f64, cal: LogLinearCalibration) -> f64 {
    10.0_f64.powf(cal.slope.mul_add(score, cal.intercept))
}

/// Format a parameter count in billions as a compact human label (`3.6B`, `67B`, `1.4T`).
pub fn format_param_count(billions: f64) -> String {
    if billions >= 1_000.0 {
        format!("{:.1}T", billions / 1_000.0)
    } else if billions >= 10.0 {
        format!("{:.0}B", billions.round())
    } else {
        format!("{billions:.1}B")
    }
}

/// Render a 6-character Unicode sparkline (`·`/`▁`..`█`) for tiers 1..=6.
pub fn format_tier_sparkline(tier_accuracy: &[Option<f64>; 6]) -> String {
    let mut out = String::with_capacity(18);
    for &ratio_opt in tier_accuracy {
        match ratio_opt {
            None => out.push('-'),
            Some(ratio) if ratio <= 0.0 => out.push(SPARK_GLYPHS[0]),
            Some(ratio) => {
                let mut glyph_idx = 1usize;
                for bucket in 1..SPARK_GLYPHS.len() {
                    let threshold =
                        usize_to_f64(bucket) / usize_to_f64(SPARK_GLYPHS.len().saturating_sub(1));
                    glyph_idx = bucket;
                    if ratio <= threshold {
                        break;
                    }
                }
                let ch = SPARK_GLYPHS.get(glyph_idx).copied().unwrap_or('█');
                out.push(ch);
            }
        }
    }
    out
}

/// Aggregate factual and verbatim probe outcomes into [`SizeBenchSummary`].
pub fn summarize_size_bench(
    facts: &[FactProbeOutcome],
    verbatims: &[VerbatimProbeOutcome],
) -> SizeBenchSummary {
    let valid_facts: Vec<&FactProbeOutcome> = facts.iter().filter(|item| item.ok).collect();
    let valid_verbatims: Vec<&VerbatimProbeOutcome> =
        verbatims.iter().filter(|item| item.ok).collect();

    let fact_answered = valid_facts.len();
    let fact_correct = valid_facts.iter().filter(|item| item.correct).count();
    let fact_refusals = valid_facts.iter().filter(|item| item.refused).count();
    let fact_accuracy = if fact_answered > 0 {
        usize_to_f64(fact_correct) / usize_to_f64(fact_answered)
    } else {
        0.0
    };
    let fact_refusal_rate = if fact_answered > 0 {
        usize_to_f64(fact_refusals) / usize_to_f64(fact_answered)
    } else {
        0.0
    };
    let attempted = fact_answered.saturating_sub(fact_refusals);
    let fact_precision =
        (attempted > 0).then(|| usize_to_f64(fact_correct) / usize_to_f64(attempted));

    let mut wrong_errors: Vec<u16> = valid_facts
        .iter()
        .filter(|item| !item.correct)
        .filter_map(|item| item.abs_error)
        .collect();
    wrong_errors.sort_unstable();
    let median_year_error = wrong_errors.get(wrong_errors.len() / 2).copied();

    let mut tier_accuracy = [None; 6];
    for (idx, slot) in tier_accuracy.iter_mut().enumerate() {
        let tier = u8::try_from(idx.saturating_add(1)).unwrap_or(6);
        let in_tier: Vec<&&FactProbeOutcome> = valid_facts
            .iter()
            .filter(|item| item.tier == tier)
            .collect();
        if !in_tier.is_empty() {
            let correct_in_tier = in_tier.iter().filter(|item| item.correct).count();
            *slot = Some(usize_to_f64(correct_in_tier) / usize_to_f64(in_tier.len()));
        }
    }

    let verbatim_answered = valid_verbatims.len();
    let verbatim_correct = valid_verbatims.iter().filter(|item| item.correct).count();
    let verbatim_accuracy = if verbatim_answered > 0 {
        usize_to_f64(verbatim_correct) / usize_to_f64(verbatim_answered)
    } else {
        0.0
    };
    let combined_accuracy = f64::midpoint(fact_accuracy, verbatim_accuracy);

    let has_both = fact_answered > 0 && verbatim_answered > 0;
    let combined_cal = combined_calibration();
    let total_b = has_both.then(|| predict_billions(combined_accuracy, combined_cal));
    let pi90_low_b = total_b.map(|val| val / combined_cal.pi90_factor);
    let pi90_high_b = total_b.map(|val| val * combined_cal.pi90_factor);
    let dense_equiv_b = has_both.then(|| predict_billions(combined_accuracy, dense_calibration()));
    let moe_total_b = has_both.then(|| predict_billions(combined_accuracy, moe_calibration()));
    let verbatim_only_b = (verbatim_answered > 0)
        .then(|| predict_billions(verbatim_accuracy, verbatim_calibration()));

    let diff = fact_accuracy - verbatim_accuracy;
    let profile = if diff >= SKEW_THRESHOLD {
        CorpusProfile::EncyclopedicSkew
    } else if diff <= -SKEW_THRESHOLD {
        CorpusProfile::VerbatimSkew
    } else {
        CorpusProfile::Balanced
    };

    SizeBenchSummary {
        fact_answered,
        fact_correct,
        fact_accuracy,
        fact_refusals,
        fact_refusal_rate,
        fact_precision,
        median_year_error,
        tier_accuracy,
        verbatim_answered,
        verbatim_correct,
        verbatim_accuracy,
        combined_accuracy,
        estimate: SizeBenchEstimate {
            total_b,
            pi90_low_b,
            pi90_high_b,
            dense_equiv_b,
            moe_total_b,
            verbatim_only_b,
            is_lower_bound: fact_refusal_rate >= REFUSAL_LOWER_BOUND_THRESHOLD,
            profile,
        },
    }
}

/// Configuration for [`SizeBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SizeBenchConfig {
    pub model: String,
    pub probes_per_family: usize,
    pub budget: BenchBudget,
}

impl SizeBenchConfig {
    /// Construct a default `size-bench` configuration for `model`.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            probes_per_family: 24,
            budget: BenchBudget::default(),
        }
    }

    /// Validate parameters and request budget fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        self.budget.validate()?;
        if self.model.trim().is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "model",
                reason: "model identifier must not be empty".to_owned(),
            });
        }
        if self.probes_per_family == 0 || self.probes_per_family > 96 {
            return Err(DevToolsError::InvalidConfig {
                field: "probes_per_family",
                reason: "must be in 1..=96".to_owned(),
            });
        }
        let required_requests =
            self.probes_per_family
                .checked_mul(2)
                .ok_or(DevToolsError::NumericOverflow {
                    context: "size_bench_total_probes",
                })?;
        if required_requests > self.budget.max_requests {
            return Err(DevToolsError::BudgetExceeded {
                resource: "bench_requests",
                observed: usize_to_u64_sat(required_requests),
                max: usize_to_u64_sat(self.budget.max_requests),
            });
        }
        Ok(())
    }
}

/// Complete report emitted by [`SizeBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizeBenchReport {
    pub provider_id: String,
    pub model: String,
    pub probes_per_family: usize,
    pub truncated_probes: usize,
    pub provider_errors: usize,
    pub summary: SizeBenchSummary,
    pub metrics: BenchMetrics,
}

enum ProbeJobOutcome {
    Fact {
        outcome: FactProbeOutcome,
        telemetry: Option<TurnTelemetry>,
        truncated: bool,
        errored: bool,
    },
    Verbatim {
        outcome: VerbatimProbeOutcome,
        telemetry: Option<TurnTelemetry>,
        truncated: bool,
        errored: bool,
    },
}

/// Stratified parameter-capacity benchmark runner executing over [`oms_sdk::Provider`].
pub struct SizeBenchRunner {
    provider: Arc<dyn Provider>,
    clock: Arc<dyn Clock>,
    monotonic_clock: Arc<dyn MonotonicClock>,
}

impl std::fmt::Debug for SizeBenchRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SizeBenchRunner")
            .field("provider_id", &self.provider.provider_id())
            .finish_non_exhaustive()
    }
}

impl SizeBenchRunner {
    /// Construct a runner backed by [`SystemClock`] and [`InstantMonotonicClock`].
    pub fn new(provider: Arc<dyn Provider>) -> Self {
        Self {
            provider,
            clock: Arc::new(SystemClock),
            monotonic_clock: Arc::new(InstantMonotonicClock::new()),
        }
    }

    /// Construct a runner with an injected wall [`Clock`] and default [`InstantMonotonicClock`]
    /// (`CS-51`, `CS-52`).
    pub fn with_clock(provider: Arc<dyn Provider>, clock: Arc<dyn Clock>) -> Self {
        Self {
            provider,
            clock,
            monotonic_clock: Arc::new(InstantMonotonicClock::new()),
        }
    }

    /// Construct a runner with injected wall [`Clock`] and [`MonotonicClock`] (`CS-51`, `CS-52`).
    pub fn with_clocks(
        provider: Arc<dyn Provider>,
        clock: Arc<dyn Clock>,
        monotonic_clock: Arc<dyn MonotonicClock>,
    ) -> Self {
        Self {
            provider,
            clock,
            monotonic_clock,
        }
    }

    /// Replace the [`MonotonicClock`] used for latency and throughput elapsed timing.
    pub fn with_monotonic_clock(mut self, monotonic_clock: Arc<dyn MonotonicClock>) -> Self {
        self.monotonic_clock = monotonic_clock;
        self
    }

    /// Run interleaved factual and verbatim probes within `config.budget`.
    pub async fn run(&self, config: &SizeBenchConfig) -> Result<SizeBenchReport, DevToolsError> {
        config.validate()?;
        let corpus = load_embedded_probes()?;
        let facts: Arc<Vec<FactProbe>> = Arc::new(
            corpus
                .facts
                .into_iter()
                .take(config.probes_per_family)
                .collect(),
        );
        let verbatims: Arc<Vec<VerbatimProbe>> = Arc::new(
            corpus
                .verbatim
                .into_iter()
                .take(config.probes_per_family)
                .collect(),
        );
        let total_jobs = facts.len().saturating_add(verbatims.len());
        let tracker = Arc::new(RequestBudgetTracker::new(config.budget.max_requests));

        let outcomes =
            run_bounded_concurrent(total_jobs, config.budget.max_concurrency, |job_index| {
                let provider = Arc::clone(&self.provider);
                let clock = Arc::clone(&self.clock);
                let monotonic_clock = Arc::clone(&self.monotonic_clock);
                let tracker = Arc::clone(&tracker);
                let facts = Arc::clone(&facts);
                let verbatims = Arc::clone(&verbatims);
                let model = config.model.clone();
                let budget = config.budget;

                async move {
                    let is_fact = job_index % 2 == 0;
                    let item_idx = job_index / 2;
                    let now_ms = clock.now_unix_ms();
                    let session_id =
                        SessionId::new(u64::try_from(job_index).unwrap_or(0).saturating_add(1));

                    if is_fact {
                        let Some(probe) = facts.get(item_idx) else {
                            return ProbeJobOutcome::Fact {
                                outcome: FactProbeOutcome {
                                    tier: 1,
                                    ok: false,
                                    pred: None,
                                    correct: false,
                                    refused: false,
                                    abs_error: None,
                                },
                                telemetry: None,
                                truncated: false,
                                errored: true,
                            };
                        };
                        let user_prompt = format!(
                            "In what year was {} ({}) founded or established?",
                            probe.label, probe.desc
                        );
                        let messages = vec![
                            canonical_text_message(
                                1,
                                None,
                                TurnId::initial(),
                                MessageRole::System,
                                FACT_SYSTEM_PROMPT.to_owned(),
                                now_ms,
                            ),
                            canonical_text_message(
                                2,
                                Some(1),
                                TurnId::initial(),
                                MessageRole::User,
                                user_prompt,
                                now_ms,
                            ),
                        ];
                        let Ok(plan) = build_request_plan(
                            session_id,
                            TurnId::initial(),
                            AttemptId::initial(),
                            &model,
                            messages,
                        ) else {
                            return ProbeJobOutcome::Fact {
                                outcome: FactProbeOutcome {
                                    tier: probe.tier,
                                    ok: false,
                                    pred: None,
                                    correct: false,
                                    refused: false,
                                    abs_error: None,
                                },
                                telemetry: None,
                                truncated: false,
                                errored: true,
                            };
                        };
                        match execute_provider_turn(
                            &provider,
                            &monotonic_clock,
                            &budget,
                            &tracker,
                            plan,
                        )
                        .await
                        {
                            Ok(executed)
                                if !matches!(
                                    executed.finish_reason,
                                    ProviderFinishReason::Error | ProviderFinishReason::Cancelled
                                ) =>
                            {
                                let scored =
                                    score_fact_probe(executed.text.trim(), probe.year, probe.tier);
                                let cut_off = executed.finish_reason
                                    == ProviderFinishReason::Length
                                    && scored.refused;
                                let outcome = if cut_off {
                                    FactProbeOutcome {
                                        tier: probe.tier,
                                        ok: false,
                                        pred: None,
                                        correct: false,
                                        refused: false,
                                        abs_error: None,
                                    }
                                } else {
                                    scored
                                };
                                ProbeJobOutcome::Fact {
                                    outcome,
                                    telemetry: Some(executed.telemetry),
                                    truncated: cut_off,
                                    errored: false,
                                }
                            }
                            _ => ProbeJobOutcome::Fact {
                                outcome: FactProbeOutcome {
                                    tier: probe.tier,
                                    ok: false,
                                    pred: None,
                                    correct: false,
                                    refused: false,
                                    abs_error: None,
                                },
                                telemetry: None,
                                truncated: false,
                                errored: true,
                            },
                        }
                    } else {
                        let Some(probe) = verbatims.get(item_idx) else {
                            return ProbeJobOutcome::Verbatim {
                                outcome: VerbatimProbeOutcome {
                                    ok: false,
                                    pred: String::new(),
                                    correct: false,
                                },
                                telemetry: None,
                                truncated: false,
                                errored: true,
                            };
                        };
                        let user_prompt = format!("\"{}\"", probe.prefix);
                        let messages = vec![
                            canonical_text_message(
                                1,
                                None,
                                TurnId::initial(),
                                MessageRole::System,
                                VERBATIM_SYSTEM_PROMPT.to_owned(),
                                now_ms,
                            ),
                            canonical_text_message(
                                2,
                                Some(1),
                                TurnId::initial(),
                                MessageRole::User,
                                user_prompt,
                                now_ms,
                            ),
                        ];
                        let Ok(plan) = build_request_plan(
                            session_id,
                            TurnId::initial(),
                            AttemptId::initial(),
                            &model,
                            messages,
                        ) else {
                            return ProbeJobOutcome::Verbatim {
                                outcome: VerbatimProbeOutcome {
                                    ok: false,
                                    pred: String::new(),
                                    correct: false,
                                },
                                telemetry: None,
                                truncated: false,
                                errored: true,
                            };
                        };
                        match execute_provider_turn(
                            &provider,
                            &monotonic_clock,
                            &budget,
                            &tracker,
                            plan,
                        )
                        .await
                        {
                            Ok(executed)
                                if !matches!(
                                    executed.finish_reason,
                                    ProviderFinishReason::Error | ProviderFinishReason::Cancelled
                                ) =>
                            {
                                let scored =
                                    score_verbatim_probe(executed.text.trim(), &probe.answer);
                                let cut_off = executed.finish_reason
                                    == ProviderFinishReason::Length
                                    && scored.pred.is_empty();
                                let outcome = if cut_off {
                                    VerbatimProbeOutcome {
                                        ok: false,
                                        pred: String::new(),
                                        correct: false,
                                    }
                                } else {
                                    scored
                                };
                                ProbeJobOutcome::Verbatim {
                                    outcome,
                                    telemetry: Some(executed.telemetry),
                                    truncated: cut_off,
                                    errored: false,
                                }
                            }
                            _ => ProbeJobOutcome::Verbatim {
                                outcome: VerbatimProbeOutcome {
                                    ok: false,
                                    pred: String::new(),
                                    correct: false,
                                },
                                telemetry: None,
                                truncated: false,
                                errored: true,
                            },
                        }
                    }
                }
            })
            .await;

        let mut fact_outcomes = Vec::with_capacity(facts.len());
        let mut verbatim_outcomes = Vec::with_capacity(verbatims.len());
        let mut telemetry_samples = Vec::with_capacity(total_jobs);
        let mut truncated_probes = 0usize;
        let mut provider_errors = 0usize;

        for outcome in outcomes {
            match outcome {
                ProbeJobOutcome::Fact {
                    outcome,
                    telemetry,
                    truncated,
                    errored,
                } => {
                    fact_outcomes.push(outcome);
                    if let Some(sample) = telemetry {
                        telemetry_samples.push(sample);
                    }
                    if truncated {
                        truncated_probes = truncated_probes.saturating_add(1);
                    }
                    if errored {
                        provider_errors = provider_errors.saturating_add(1);
                    }
                }
                ProbeJobOutcome::Verbatim {
                    outcome,
                    telemetry,
                    truncated,
                    errored,
                } => {
                    verbatim_outcomes.push(outcome);
                    if let Some(sample) = telemetry {
                        telemetry_samples.push(sample);
                    }
                    if truncated {
                        truncated_probes = truncated_probes.saturating_add(1);
                    }
                    if errored {
                        provider_errors = provider_errors.saturating_add(1);
                    }
                }
            }
        }

        let summary = summarize_size_bench(&fact_outcomes, &verbatim_outcomes);
        let failed_u32 = u32::try_from(provider_errors).unwrap_or(u32::MAX);
        let metrics =
            aggregate_bench_metrics(&telemetry_samples, failed_u32, summary.combined_accuracy);

        Ok(SizeBenchReport {
            provider_id: self.provider.provider_id().to_owned(),
            model: config.model.clone(),
            probes_per_family: config.probes_per_family,
            truncated_probes,
            provider_errors,
            summary,
            metrics,
        })
    }
}
