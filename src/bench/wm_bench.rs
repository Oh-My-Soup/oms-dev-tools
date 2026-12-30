//! Working-memory span benchmark (`oms wm-bench`) over [`oms_sdk::Provider`].
//!
//! Generates deterministic shuffled `[N] Name` lists mixing Korean (Hangul) and Chinese
//! (Hanzi) names, runs an exponential-doubling ladder followed by bisection refinement,
//! and anchors the measured working-memory span against calibrated open-weight references.

use std::{collections::BTreeSet, sync::Arc};

use oms_contracts::{AttemptId, MessageRole, ProviderFinishReason, SessionId, TurnId};
use oms_sdk::{Clock, Provider, SystemClock, sanitize_terminal_text};
use serde::{Deserialize, Serialize};

use crate::{
    bench::{
        execution::{build_request_plan, canonical_text_message, execute_provider_turn},
        metrics::{
            BenchBudget, BenchMetrics, InstantMonotonicClock, MonotonicClock, RequestBudgetTracker,
            TurnTelemetry, aggregate_bench_metrics,
        },
    },
    error::DevToolsError,
    num::usize_to_f64,
};

const EMBEDDED_NAME_POOLS_JSON: &str = include_str!("data/wm_names.json");

const WM_BENCH_SYSTEM_PROMPT: &str = "The user message is a shuffled list of entries in the form `[N] Name`, mixing Korean names in Hangul and Chinese names in Hanzi.\n\n\
Return ONLY the Korean (Hangul) entries, sorted by their number `N` in ascending numeric order. Copy each selected line verbatim with its original `[N]` prefix. NEVER renumber entries, include Chinese (Hanzi) entries, or add headings, commentary, or code fences.";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct NamePool {
    surnames: Vec<String>,
    given_names: Vec<String>,
}

#[derive(Deserialize)]
struct NamePools {
    korean: NamePool,
    chinese: NamePool,
}

/// Whether a model achieved its span directly or via chain-of-thought reasoning tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalMode {
    Direct,
    Cot,
}

/// Stage of the exponential-doubling plus bisection search ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchStage {
    Double,
    Bisect,
}

/// Calibrated open-weight reference anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WmBenchReference {
    pub label: &'static str,
    pub span: usize,
}

const DIRECT_REFERENCES: [WmBenchReference; 6] = [
    WmBenchReference {
        label: "gemma-3-12b",
        span: 5,
    },
    WmBenchReference {
        label: "gemma-3-27b",
        span: 11,
    },
    WmBenchReference {
        label: "qwen-2.5-72b",
        span: 15,
    },
    WmBenchReference {
        label: "mistral-large-3",
        span: 18,
    },
    WmBenchReference {
        label: "deepseek-v3",
        span: 26,
    },
    WmBenchReference {
        label: "gemma-4-31b",
        span: 182,
    },
];

const COT_REFERENCES: [WmBenchReference; 7] = [
    WmBenchReference {
        label: "glm-4.7-flash",
        span: 9,
    },
    WmBenchReference {
        label: "qwen3-14b",
        span: 52,
    },
    WmBenchReference {
        label: "gpt-oss-20b",
        span: 60,
    },
    WmBenchReference {
        label: "glm-5",
        span: 143,
    },
    WmBenchReference {
        label: "qwen3.5-35b-a3b",
        span: 222,
    },
    WmBenchReference {
        label: "gpt-oss-120b",
        span: 286,
    },
    WmBenchReference {
        label: "qwen3.5-122b-a10b",
        span: 351,
    },
];

/// Return the calibrated open-weight reference anchors for `mode`.
pub const fn open_model_references(mode: RetrievalMode) -> &'static [WmBenchReference] {
    match mode {
        RetrievalMode::Direct => &DIRECT_REFERENCES,
        RetrievalMode::Cot => &COT_REFERENCES,
    }
}

/// Place a measured working-memory `span` against calibrated open-weight anchors.
pub fn format_reference_comparison(span: usize, mode: RetrievalMode) -> String {
    let anchors = open_model_references(mode);
    let Some(first) = anchors.first() else {
        return String::new();
    };
    let Some(last) = anchors.last() else {
        return String::new();
    };
    let span_f = usize_to_f64(span);
    if span_f < usize_to_f64(first.span) * 0.85 {
        return format!("below {} ({})", first.label, first.span);
    }
    if span_f > usize_to_f64(last.span) * 1.15 {
        return format!("above {} ({})", last.label, last.span);
    }

    let mut nearest = *first;
    let mut nearest_ratio = f64::INFINITY;
    for &anchor in anchors {
        let anchor_f = usize_to_f64(anchor.span);
        let ratio = (span_f / anchor_f).max(anchor_f / span_f);
        if ratio < nearest_ratio {
            nearest_ratio = ratio;
            nearest = anchor;
        }
    }
    if nearest_ratio <= 1.15 {
        return format!("≈ {} ({})", nearest.label, nearest.span);
    }
    for pair in anchors.windows(2) {
        if let (Some(lo), Some(hi)) = (pair.first(), pair.get(1)) {
            if span > lo.span && span < hi.span {
                return format!(
                    "between {} ({}) and {} ({})",
                    lo.label, lo.span, hi.label, hi.span
                );
            }
        }
    }
    format!("≈ {} ({})", nearest.label, nearest.span)
}

/// Compute ordered doubling rungs from `start` up to `max`.
pub fn doubling_rungs(start: usize, max: usize) -> Vec<usize> {
    if start == 0 || max == 0 || start > max {
        return Vec::new();
    }
    let mut rungs = Vec::new();
    let mut size = start;
    loop {
        rungs.push(size);
        if size >= max {
            break;
        }
        size = size.saturating_mul(2).min(max);
    }
    rungs
}

/// Deterministic working-memory benchmark fixture.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WmBenchCase {
    pub size: usize,
    pub input: String,
    pub expected: String,
}

struct SplitMixPrng {
    state: u64,
}

impl SplitMixPrng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    fn next_below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let bound_u64 = u64::try_from(bound).unwrap_or(u64::MAX);
        usize::try_from(self.next_u64() % bound_u64).unwrap_or(0)
    }
}

fn sample_names(
    out: &mut Vec<(String, bool)>,
    pool: &NamePool,
    count: usize,
    korean: bool,
    prng: &mut SplitMixPrng,
) -> Result<(), DevToolsError> {
    let pool_size = pool
        .surnames
        .len()
        .checked_mul(pool.given_names.len())
        .ok_or(DevToolsError::NumericOverflow {
            context: "wm_name_pool_size",
        })?;
    if count > pool_size || pool.given_names.is_empty() {
        return Err(DevToolsError::InvalidConfig {
            field: "size",
            reason: format!("requested {count} names exceeds pool capacity {pool_size}"),
        });
    }
    let mut used = BTreeSet::new();
    while used.len() < count {
        let id = prng.next_below(pool_size);
        if !used.insert(id) {
            continue;
        }
        let surname_idx = id / pool.given_names.len();
        let given_idx = id % pool.given_names.len();
        if let (Some(surname), Some(given)) = (
            pool.surnames.get(surname_idx),
            pool.given_names.get(given_idx),
        ) {
            out.push((format!("{surname}{given}"), korean));
        }
    }
    Ok(())
}

fn shuffle_slice<T>(items: &mut [T], prng: &mut SplitMixPrng) {
    let mut idx = items.len().saturating_sub(1);
    while idx > 0 {
        let swap_idx = prng.next_below(idx.saturating_add(1));
        items.swap(idx, swap_idx);
        idx = idx.saturating_sub(1);
    }
}

/// Generate a deterministic standalone `wm-bench` fixture for `(seed, size)`.
pub fn make_wm_bench_case(seed: u64, size: usize) -> Result<WmBenchCase, DevToolsError> {
    if size == 0 {
        return Err(DevToolsError::InvalidConfig {
            field: "size",
            reason: "fixture size must be at least 1".to_owned(),
        });
    }
    let pools: NamePools =
        serde_json::from_str(EMBEDDED_NAME_POOLS_JSON).map_err(|source| DevToolsError::Json {
            context: "wm_bench.name_pools",
            source,
        })?;
    let mixed_seed = seed ^ u64::try_from(size).unwrap_or(0).wrapping_mul(0x9e37_79b9);
    let mut prng = SplitMixPrng::new(mixed_seed);
    let korean_count = size.div_ceil(2);
    let chinese_count = size.saturating_sub(korean_count);

    let mut names = Vec::with_capacity(size);
    sample_names(&mut names, &pools.korean, korean_count, true, &mut prng)?;
    sample_names(&mut names, &pools.chinese, chinese_count, false, &mut prng)?;
    shuffle_slice(&mut names, &mut prng);

    let mut expected_lines = Vec::with_capacity(korean_count);
    let mut display_lines = Vec::with_capacity(size);
    for (idx, (text, is_korean)) in names.into_iter().enumerate() {
        let line = format!("[{}] {text}", idx.saturating_add(1));
        if is_korean {
            expected_lines.push(line.clone());
        }
        display_lines.push(line);
    }
    shuffle_slice(&mut display_lines, &mut prng);

    Ok(WmBenchCase {
        size,
        input: display_lines.join("\n"),
        expected: expected_lines.join("\n"),
    })
}

/// Scored verdict for a single `wm-bench` reply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "kebab-case")]
pub enum WmBenchScore {
    Pass {
        matched: usize,
        expected_count: usize,
        fidelity: f64,
    },
    Format {
        matched: usize,
        expected_count: usize,
        missing: usize,
        extra: usize,
        fidelity: f64,
    },
    Selection {
        matched: usize,
        expected_count: usize,
        missing: usize,
        extra: usize,
        fidelity: f64,
    },
    Order {
        matched: usize,
        expected_count: usize,
        misordered: usize,
        fidelity: f64,
    },
}

fn is_hangul_syllable(ch: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&ch)
}

fn is_han_ideograph(ch: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ('\u{3400}'..='\u{4DBF}').contains(&ch)
}

fn parse_name_line_ordinal(line: &str) -> Option<usize> {
    let rest = line.strip_prefix('[')?;
    let close_idx = rest.find("] ")?;
    let num_str = rest.get(..close_idx)?;
    if num_str.is_empty()
        || num_str.starts_with('0')
        || !num_str.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let ordinal = num_str.parse::<usize>().ok()?;
    let name = rest.get(close_idx.saturating_add(2)..)?;
    let chars: Vec<char> = name.chars().collect();
    if chars.len() != 3 {
        return None;
    }
    let all_hangul = chars.iter().copied().all(is_hangul_syllable);
    let all_han = chars.iter().copied().all(is_han_ideograph);
    (all_hangul || all_han).then_some(ordinal)
}

/// Score a model reply against `expected`, ignoring outer whitespace, blank lines, and CRLF.
pub fn score_wm_bench_reply(reply: &str, expected: &str) -> WmBenchScore {
    let expected_lines: Vec<&str> = expected.split('\n').collect();
    let expected_count = expected_lines.len();
    let normalized = reply.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();

    if lines.len() == expected_count
        && lines
            .iter()
            .zip(&expected_lines)
            .all(|(actual, want)| actual == want)
    {
        return WmBenchScore::Pass {
            matched: expected_count,
            expected_count,
            fidelity: 1.0,
        };
    }

    let mut missing: BTreeSet<&str> = expected_lines.into_iter().collect();
    let mut extra = 0usize;
    let mut invalid_format = false;
    let mut ordinals = Vec::with_capacity(lines.len());

    for line in &lines {
        match parse_name_line_ordinal(line) {
            Some(ordinal) => ordinals.push(ordinal),
            None => invalid_format = true,
        }
        if !missing.remove(line) {
            extra = extra.saturating_add(1);
        }
    }

    let matched = expected_count.saturating_sub(missing.len());
    let union_count = expected_count.saturating_add(extra);
    let fidelity = if union_count > 0 {
        usize_to_f64(matched) / usize_to_f64(union_count)
    } else {
        0.0
    };

    if invalid_format || lines.is_empty() {
        return WmBenchScore::Format {
            matched,
            expected_count,
            missing: missing.len(),
            extra,
            fidelity,
        };
    }
    if !missing.is_empty() || extra > 0 {
        return WmBenchScore::Selection {
            matched,
            expected_count,
            missing: missing.len(),
            extra,
            fidelity,
        };
    }

    let mut misordered = 0usize;
    for pair in ordinals.windows(2) {
        if let (Some(&prev), Some(&curr)) = (pair.first(), pair.get(1)) {
            if curr < prev {
                misordered = misordered.saturating_add(1);
            }
        }
    }
    WmBenchScore::Order {
        matched: expected_count,
        expected_count,
        misordered,
        fidelity: 1.0,
    }
}

/// Outcome of one list-size probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "kebab-case")]
pub enum WmBenchResult {
    Scored(WmBenchScore),
    OutputLimit,
    ProviderError { error: String },
}

impl WmBenchResult {
    /// Returns `true` when the probe passed cleanly.
    pub const fn is_pass(&self) -> bool {
        matches!(self, Self::Scored(WmBenchScore::Pass { .. }))
    }

    /// Returns `true` when the non-pass came from the model's answer rather than limits/errors.
    pub const fn is_task_failure(&self) -> bool {
        matches!(
            self,
            Self::Scored(
                WmBenchScore::Format { .. }
                    | WmBenchScore::Selection { .. }
                    | WmBenchScore::Order { .. }
            )
        )
    }

    /// Human-readable sanitized summary of this probe result.
    pub fn describe(&self) -> String {
        match self {
            Self::Scored(WmBenchScore::Pass { .. }) => "pass".to_owned(),
            Self::Scored(WmBenchScore::Format { fidelity, .. }) => {
                format!("invalid format ({:.1}% match)", fidelity * 100.0)
            }
            Self::Scored(WmBenchScore::Order { misordered, .. }) => {
                let suffix = if *misordered == 1 { "" } else { "s" };
                format!("wrong order ({misordered} inversion{suffix})")
            }
            Self::Scored(WmBenchScore::Selection {
                missing,
                extra,
                fidelity,
                ..
            }) => {
                format!(
                    "wrong selection ({missing} miss, {extra} extra, {:.1}%)",
                    fidelity * 100.0
                )
            }
            Self::OutputLimit => "output token limit".to_owned(),
            Self::ProviderError { error } => {
                format!("provider: {}", sanitize_terminal_text(error).trim())
            }
        }
    }
}

/// Full record of one list-size probe attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WmBenchAttempt {
    pub size: usize,
    pub stage: SearchStage,
    pub result: WmBenchResult,
    pub duration_ms: f64,
    pub used_thinking: bool,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
}

/// Estimated working-memory span and calibrated reference bracket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WmBenchEstimate {
    pub span: Option<usize>,
    pub lower_bound: Option<usize>,
    pub upper_bound: Option<usize>,
    pub mode: RetrievalMode,
    pub reference: Option<String>,
}

/// Configuration for [`WmBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WmBenchConfig {
    pub model: String,
    pub seed: u64,
    pub start: usize,
    pub max: usize,
    pub refine: usize,
    pub budget: BenchBudget,
}

impl WmBenchConfig {
    /// Construct a default `wm-bench` configuration for `model`.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            seed: 1,
            start: 4,
            max: 256,
            refine: 2,
            budget: BenchBudget::default(),
        }
    }

    /// Validate parameters fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        self.budget.validate()?;
        if self.model.trim().is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "model",
                reason: "model identifier must not be empty".to_owned(),
            });
        }
        if self.start == 0 || self.max == 0 || self.start > self.max || self.max > 4_096 {
            return Err(DevToolsError::InvalidConfig {
                field: "start/max",
                reason: "require 1 <= start <= max <= 4096".to_owned(),
            });
        }
        if self.refine > 16 {
            return Err(DevToolsError::InvalidConfig {
                field: "refine",
                reason: "must be <= 16".to_owned(),
            });
        }
        Ok(())
    }
}

/// Complete report emitted by [`WmBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WmBenchReport {
    pub provider_id: String,
    pub model: String,
    pub seed: u64,
    pub largest_pass: Option<usize>,
    pub stop_size: Option<usize>,
    pub estimate: WmBenchEstimate,
    pub metrics: BenchMetrics,
    pub attempts: Vec<WmBenchAttempt>,
}

/// Working-memory span benchmark runner executing over [`oms_sdk::Provider`].
pub struct WmBenchRunner {
    provider: Arc<dyn Provider>,
    clock: Arc<dyn Clock>,
    monotonic_clock: Arc<dyn MonotonicClock>,
}

impl std::fmt::Debug for WmBenchRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WmBenchRunner")
            .field("provider_id", &self.provider.provider_id())
            .finish_non_exhaustive()
    }
}

struct WmProbeContext {
    tracker: RequestBudgetTracker,
    session_counter: u64,
    telemetry_samples: Vec<TurnTelemetry>,
    failed_requests: u32,
}

impl WmBenchRunner {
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

    /// Execute the doubling ladder and bisection refinement within `config.budget`.
    pub async fn run(&self, config: &WmBenchConfig) -> Result<WmBenchReport, DevToolsError> {
        config.validate()?;
        let mut ctx = WmProbeContext {
            tracker: RequestBudgetTracker::new(config.budget.max_requests),
            session_counter: 1,
            telemetry_samples: Vec::new(),
            failed_requests: 0,
        };
        let mut attempts = Vec::new();
        let mut largest_pass: Option<usize> = None;
        let mut stop_attempt: Option<WmBenchAttempt> = None;

        for size in doubling_rungs(config.start, config.max) {
            if ctx.tracker.dispatched() >= config.budget.max_requests {
                break;
            }
            let attempt = self
                .run_probe(config, size, SearchStage::Double, &mut ctx)
                .await?;
            let passed = attempt.result.is_pass();
            attempts.push(attempt.clone());
            if passed {
                largest_pass = Some(size);
            } else {
                stop_attempt = Some(attempt);
                break;
            }
        }

        if let (Some(mut lo), Some(first_fail)) = (largest_pass, stop_attempt.clone()) {
            if first_fail.result.is_task_failure() {
                let mut hi = first_fail.size;
                for _ in 0..config.refine {
                    if hi.saturating_sub(lo) < 2
                        || ctx.tracker.dispatched() >= config.budget.max_requests
                    {
                        break;
                    }
                    let mid = lo.saturating_add(hi.saturating_sub(lo) / 2);
                    if mid <= lo || mid >= hi {
                        break;
                    }
                    let attempt = self
                        .run_probe(config, mid, SearchStage::Bisect, &mut ctx)
                        .await?;
                    attempts.push(attempt.clone());
                    if attempt.result.is_pass() {
                        lo = mid;
                        largest_pass = Some(mid);
                    } else if attempt.result.is_task_failure() {
                        hi = mid;
                        stop_attempt = Some(attempt);
                    } else {
                        break;
                    }
                }
            }
        }

        let mode = if attempts.iter().any(|item| item.used_thinking) {
            RetrievalMode::Cot
        } else {
            RetrievalMode::Direct
        };
        let task_failure = stop_attempt
            .as_ref()
            .filter(|attempt| attempt.result.is_task_failure());
        let span = match (largest_pass, task_failure) {
            (Some(lo), Some(fail)) => Some(geometric_midpoint_rounded(lo, fail.size)),
            _ => None,
        };
        let lower_bound = largest_pass.or_else(|| task_failure.map(|_| 0));
        let upper_bound = task_failure.map(|fail| fail.size);
        let reference = span.map(|measured| format_reference_comparison(measured, mode));

        let score = largest_pass.map_or(0.0, |passed_size| {
            (usize_to_f64(passed_size) / usize_to_f64(config.max)).clamp(0.0, 1.0)
        });
        let metrics = aggregate_bench_metrics(&ctx.telemetry_samples, ctx.failed_requests, score);

        Ok(WmBenchReport {
            provider_id: self.provider.provider_id().to_owned(),
            model: config.model.clone(),
            seed: config.seed,
            largest_pass,
            stop_size: stop_attempt.map(|attempt| attempt.size),
            estimate: WmBenchEstimate {
                span,
                lower_bound,
                upper_bound,
                mode,
                reference,
            },
            metrics,
            attempts,
        })
    }

    async fn run_probe(
        &self,
        config: &WmBenchConfig,
        size: usize,
        stage: SearchStage,
        ctx: &mut WmProbeContext,
    ) -> Result<WmBenchAttempt, DevToolsError> {
        let fixture = make_wm_bench_case(config.seed, size)?;
        let now_ms = self.clock.now_unix_ms();
        let session_id = SessionId::new(ctx.session_counter);
        ctx.session_counter = ctx.session_counter.saturating_add(1);

        let messages = vec![
            canonical_text_message(
                1,
                None,
                TurnId::initial(),
                MessageRole::System,
                WM_BENCH_SYSTEM_PROMPT.to_owned(),
                now_ms,
            ),
            canonical_text_message(
                2,
                Some(1),
                TurnId::initial(),
                MessageRole::User,
                fixture.input,
                now_ms,
            ),
        ];
        let plan = build_request_plan(
            session_id,
            TurnId::initial(),
            AttemptId::initial(),
            &config.model,
            messages,
        )?;

        match execute_provider_turn(
            &self.provider,
            &self.monotonic_clock,
            &config.budget,
            &ctx.tracker,
            plan,
        )
        .await
        {
            Ok(executed) => {
                if matches!(
                    executed.finish_reason,
                    ProviderFinishReason::Error | ProviderFinishReason::Cancelled
                ) {
                    ctx.failed_requests = ctx.failed_requests.saturating_add(1);
                    return Ok(WmBenchAttempt {
                        size,
                        stage,
                        result: WmBenchResult::ProviderError {
                            error: format!("provider finished with {:?}", executed.finish_reason),
                        },
                        duration_ms: executed.telemetry.duration_ms,
                        used_thinking: executed.used_thinking,
                        output_tokens: executed.telemetry.output_tokens,
                        reasoning_tokens: executed.reasoning_tokens,
                    });
                }
                ctx.telemetry_samples.push(executed.telemetry);
                let result = if executed.finish_reason == ProviderFinishReason::Length {
                    WmBenchResult::OutputLimit
                } else {
                    WmBenchResult::Scored(score_wm_bench_reply(&executed.text, &fixture.expected))
                };
                Ok(WmBenchAttempt {
                    size,
                    stage,
                    result,
                    duration_ms: executed.telemetry.duration_ms,
                    used_thinking: executed.used_thinking,
                    output_tokens: executed.telemetry.output_tokens,
                    reasoning_tokens: executed.reasoning_tokens,
                })
            }
            Err(err) => {
                ctx.failed_requests = ctx.failed_requests.saturating_add(1);
                Ok(WmBenchAttempt {
                    size,
                    stage,
                    result: WmBenchResult::ProviderError {
                        error: err.to_string(),
                    },
                    duration_ms: 0.0,
                    used_thinking: false,
                    output_tokens: 0,
                    reasoning_tokens: 0,
                })
            }
        }
    }
}

/// Exact integer-rounded geometric midpoint `round(sqrt(lo * hi))` with zero float casts.
fn geometric_midpoint_rounded(lo: usize, hi: usize) -> usize {
    let product = u128::try_from(lo)
        .unwrap_or(0)
        .saturating_mul(u128::try_from(hi).unwrap_or(0));
    let root = product.isqrt();
    let next = root.saturating_add(1);
    let dist_lo = product.saturating_sub(root.saturating_mul(root));
    let dist_hi = next.saturating_mul(next).saturating_sub(product);
    let rounded = if dist_hi < dist_lo { next } else { root };
    usize::try_from(rounded).unwrap_or(usize::MAX)
}
